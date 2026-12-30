import csv
import hashlib
import json
import math
import random
from collections import Counter, defaultdict

from .catalog import CLASSIFICATION, REGRESSION, SCHEMA_VERSION, SEED, TASKS, TEXT_LIMITS
from .images import decode_image
from .store import valid_filename

MAX_ROWS = 6000
MAX_COLUMNS = 64
MAX_FEATURES = 32
MAX_CATEGORIES = 128
MAX_ERRORS = 6
SPLIT_VERSION = 1


class InvalidData(ValueError):
    pass


def valid_text(value):
    return "\x00" not in value and not any("\ud800" <= character <= "\udfff" for character in value)


def clean_value(value):
    if isinstance(value, str):
        return value[:180]
    if value is None or isinstance(value, (bool, int)) or isinstance(value, float) and math.isfinite(value):
        return value
    return "…"


def read_rows(directory, task):
    formats = TASKS[task]["formats"]
    tables = [file for file in directory.iterdir() if file.suffix.lower().removeprefix(".") in formats]
    if len(tables) != 1:
        raise InvalidData(f"Upload exactly one {' or '.join(item.upper() for item in formats)} data file.")
    path = tables[0]
    rows, columns, errors = [], {}, []
    try:
        with path.open(encoding="utf-8-sig", newline="") as source:
            if path.suffix.lower() == ".csv":
                reader = csv.DictReader(source, strict=True)
                fields = reader.fieldnames or []
                if len(set(fields)) != len(fields) or any(not field.strip() or len(field) > 100 for field in fields):
                    raise InvalidData("CSV column names must be unique, non-empty, and at most 100 characters.")
                raw = enumerate(reader, 2)
            else:
                raw = enumerate(source, 1)
            for count, (line, value) in enumerate(raw, 1):
                if count > MAX_ROWS:
                    raise InvalidData(f"The dataset exceeds {MAX_ROWS:,} rows.")
                try:
                    value = json.loads(value) if isinstance(value, str) else value
                    if not isinstance(value, dict) or any(
                        key is None or not key.strip() or len(key) > 100 or not valid_text(key)
                        or isinstance(cell, (dict, list)) or isinstance(cell, str) and not valid_text(cell)
                        for key, cell in value.items()
                    ):
                        raise ValueError()
                    columns.update(dict.fromkeys(value))
                    if len(columns) > MAX_COLUMNS:
                        raise InvalidData(f"Datasets can contain at most {MAX_COLUMNS} columns.")
                    rows.append((line, value))
                except InvalidData:
                    raise
                except (ValueError, RecursionError):
                    errors.append(f"Row {line}: use one record with scalar values and the declared columns.")
                    if len(errors) == MAX_ERRORS:
                        break
    except (UnicodeError, csv.Error):
        raise InvalidData("The data file must be well-formed UTF-8 CSV or JSONL.") from None
    if errors:
        raise InvalidData(" ".join(errors))
    if not rows:
        raise InvalidData("The data file contains no examples.")
    return list(columns), rows


def preview(directory, task):
    columns, rows = read_rows(directory, task)
    return {"columns": columns, "row_count": len(rows),
            "rows": [{key: clean_value(row.get(key)) for key in columns} for _, row in rows[:5]]}


def numeric(value):
    if isinstance(value, bool) or not isinstance(value, (int, float, str)):
        raise ValueError()
    number = float(value)
    if not math.isfinite(number) or abs(number) > 1e12:
        raise ValueError()
    return number


def text_value(value, limit):
    if not isinstance(value, str) or not value.strip() or len(value) > limit or not valid_text(value):
        raise ValueError()
    return value


def feature_value(value, kind):
    if value is None or value == "":
        return None
    return numeric(value) if kind == "numeric" else text_value(value, 120)


def validate_mapping(task, columns, mapping, features):
    fields = TASKS[task]["fields"]
    if set(mapping) != set(fields) or len(set(mapping.values())) != len(fields) or any(
        value not in columns for value in mapping.values()
    ):
        raise InvalidData("Map each required field to a different column in the uploaded data.")
    if task.startswith("tabular"):
        if not 1 <= len(features) <= MAX_FEATURES or any(
            feature not in columns or feature in mapping.values() or kind not in {"numeric", "categorical"}
            for feature, kind in features.items()
        ):
            raise InvalidData(f"Declare 1–{MAX_FEATURES} feature columns and choose a numeric or categorical type for each.")
    elif features:
        raise InvalidData("This task uses its mapped fields.")


def group_id(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def partition(groups, task, seed):
    buckets = defaultdict(list)
    field = "label" if task == "image-classification" else "target"
    for group, rows in groups.items():
        if task in CLASSIFICATION:
            labels = {row[field] for row in rows}
            if len(labels) != 1:
                raise InvalidData("Identical inputs must have the same classification label.")
            (label,) = labels
        else:
            label = ""
        buckets[label].append(group)
    if task in CLASSIFICATION and not 2 <= len(buckets) <= 64:
        raise InvalidData("Use 2 to 64 classes. Each class needs at least three distinct inputs.")
    rng = random.Random(seed)
    splits = {name: [] for name in ("train", "validation", "test")}
    for label in sorted(buckets):
        entries = sorted(buckets[label])
        if len(entries) < 3:
            raise InvalidData("Each class needs at least three distinct inputs." if label else
                              "Use at least three distinct inputs for training, validation, and test.")
        rng.shuffle(entries)
        held_out = max(1, round(0.15 * len(entries)))
        slices = (entries[2 * held_out:], entries[:held_out], entries[held_out:2 * held_out])
        for split, ids in zip(splits, slices):
            for group in ids:
                splits[split].extend(groups[group])
    for rows in splits.values():
        rng.shuffle(rows)
    return splits, sorted(buckets) if task in CLASSIFICATION else []


def validate(directory, output, base_root, task, config):
    columns, records = read_rows(directory, task)
    mapping, features = config["mapping"], config["features"]
    validate_mapping(task, columns, mapping, features)
    if task == "question-answering":
        from .neural import qa_indices, tokenizer_for
        tokenizer = tokenizer_for(base_root / "distilbert")
    groups, errors, images = defaultdict(list), [], {}
    category_sets = {feature: set() for feature, kind in features.items() if kind == "categorical"}
    for line, raw in records:
        row = {}
        field = ""
        try:
            for field, column in mapping.items():
                value = raw.get(column)
                if field == "target" and task in REGRESSION:
                    row[field] = numeric(value)
                elif field == "answer_start":
                    if type(value) is not int or value < 0:
                        raise ValueError()
                    row[field] = value
                else:
                    limit = 80 if field == "target" and task in CLASSIFICATION else TEXT_LIMITS[field]
                    row[field] = text_value(value, limit)
            if features:
                row["features"] = {}
                for field, kind in features.items():
                    value = feature_value(raw.get(field), kind)
                    row["features"][field] = value
                    if field in category_sets and value is not None:
                        category_sets[field].add(value)
                        if len(category_sets[field]) > MAX_CATEGORIES:
                            raise InvalidData(f"Row {line}: categorical feature {field!r} has too many unique values.")
                group = group_id(row["features"])
            elif task == "image-classification":
                field = "image_id"
                name = row.pop("image_id")
                if not valid_filename(name) or not (directory / name).is_file():
                    raise InvalidData(f"Row {line}: image_id must match an uploaded JPEG or PNG filename.")
                if name not in images:
                    with (directory / name).open("rb") as source:
                        image = decode_image(source)
                    fingerprint = hashlib.sha256(image.tobytes() + repr(image.size).encode()).hexdigest()
                    normalized = f"image-{fingerprint}.png"
                    if not (output / normalized).exists():
                        image.save(output / normalized, "PNG")
                    images[name] = normalized
                row["image"] = images[name]
                group = images[name]
            elif task == "question-answering":
                field = "answer_start"
                start = row[field]
                end = start + len(row["answer"])
                if row["context"][start:end] != row["answer"] or qa_indices(tokenizer, row)[1] is None:
                    raise InvalidData(f"Row {line}: the answer must match its zero-based Unicode offset and align with tokens in the bounded passage.")
                group = group_id(row["context"])
            else:
                group = group_id(row[TASKS[task]["fields"][0]])
            groups[group].append(row)
        except InvalidData as exc:
            errors.append(str(exc))
        except (ValueError, OverflowError, OSError):
            errors.append(f"Row {line}: invalid value for {field!r}.")
        if len(errors) == MAX_ERRORS:
            break
    if errors:
        raise InvalidData(" ".join(errors))
    splits, labels = partition(groups, task, SEED)
    schema = {"features": features, "labels": labels}
    summary = {
        "schema_version": SCHEMA_VERSION, "split_version": SPLIT_VERSION, "seed": SEED, "row_count": len(records),
        "splits": {name: len(rows) for name, rows in splits.items()}, "schema": schema,
    }
    flat = [row for rows in splits.values() for row in rows]
    if labels:
        summary["classes"] = dict(Counter(row["label" if task == "image-classification" else "target"] for row in flat))
    if task in REGRESSION:
        values = [row["target"] for row in flat]
        summary["target"] = {"min": min(values), "max": max(values), "mean": sum(values) / len(values)}
    (output / "dataset.json").write_text(
        json.dumps({"task": task, **summary, "partitions": splits}, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    return summary
