from pathlib import Path

import pytest

from tune.data import InvalidData, group_id, partition, preview, validate
from tune.fixtures import fixture
from tune.images import decode_image


def test_catalog_enables_prepared_tasks_independently():
    from tune.catalog import lane_for
    from tune.config import Settings

    settings = Settings(cpu_tasks=frozenset({"text-classification"}), gpu_tasks=frozenset({"translation"}))
    assert lane_for("text-classification", settings) == "cpu"
    assert lane_for("translation", settings) == "gpu"
    assert lane_for("tabular-regression", settings) == "cpu"
    assert lane_for("summarization", settings) is None


def test_neural_and_tabular_presets_expose_supported_compute():
    from tune.catalog import catalog
    from tune.config import Settings

    entries = {entry["id"]: entry for entry in catalog(Settings())}
    assert [item["id"] for item in entries["llm"]["presets"]] == ["quick"]
    for task, entry in entries.items():
        if task != "llm":
            assert [item["id"] for item in entry["presets"]] == ["balanced", "light", "performance"]
            assert entry["default_preset"] == "balanced"
        if task.startswith("tabular"):
            assert entry["inference_devices"] == ["cpu"]
            assert [item["trials"] for item in entry["presets"]] == [3, 1, 5]
        else:
            assert entry["inference_devices"] == ["cpu", "gpu"]


def partition_ids(splits):
    return {part: {row["text"] for row in rows} for part, rows in splits.items()}


def test_seeded_splits_preserve_groups_and_classes():
    groups = {group_id(text): [{"text": text, "target": label}] * (i + 1)
              for label in ("access", "billing") for i in range(8) for text in [f"{label} example {i}"]}
    first, labels = partition(groups, "text-classification", 42)
    second, _ = partition(dict(reversed(list(groups.items()))), "text-classification", 42)
    ids = partition_ids(first)
    assert first == second
    assert labels == ["access", "billing"]
    assert not ids["train"] & ids["validation"]
    assert not ids["train"] & ids["test"]
    assert not ids["validation"] & ids["test"]
    assert all({row["target"] for row in rows} == set(labels) for rows in first.values())


def test_qa_unicode_offsets_and_token_boundaries(tmp_path):
    from transformers import BertTokenizerFast

    from tune.neural import best_span, qa_indices

    vocab = tmp_path / "vocab.txt"
    vocab.write_text("[PAD]\n[UNK]\n[CLS]\n[SEP]\n[MASK]\nwho\n?\na\ngreeted\ncafe\n.\n")
    tokenizer = BertTokenizerFast(vocab_file=str(vocab), do_lower_case=True)
    text = "A 🛰 greeted café."
    start = text.index("café")
    row = {"context": text, "question": "who?", "answer": "café", "answer_start": start}
    _, span, offsets = qa_indices(tokenizer, row)
    assert span is not None
    starts, ends = [0] * len(offsets), [0] * len(offsets)
    starts[span[0]], ends[span[1]] = 10, 10
    assert best_span(text, offsets, starts, ends) == {"answer": "café", "start": start, "end": start + 4}
    assert qa_indices(tokenizer, {**row, "answer": "afé", "answer_start": start + 1})[1] is None


def test_tabular_validation_and_bounded_errors(tmp_path):
    directory = tmp_path / "raw"
    output = tmp_path / "out"
    directory.mkdir()
    output.mkdir()
    data = directory / "My data.csv"
    data.write_bytes(fixture("tabular-regression")["examples.csv"])
    config = {"mapping": {"target": "target"}, "features": {"distance_km": "numeric", "zone": "categorical"}}
    assert preview(directory, "tabular-regression")["row_count"] == 16
    summary = validate(directory, output, Path("/tmp"), "tabular-regression", config)
    assert sum(summary["splits"].values()) == 16
    assert summary["target"]["min"] < summary["target"]["mean"] < summary["target"]["max"]
    data.write_text("distance_km,zone,target\n" + "2,outer,inf\n" * 20)
    with pytest.raises(InvalidData) as error:
        validate(directory, output, Path("/tmp"), "tabular-regression", config)
    assert str(error.value).count("Row ") == 6


def test_image_metadata_removed_and_non_images_rejected():
    import io
    from PIL import Image

    stream = io.BytesIO()
    image = Image.new("RGB", (48, 48))
    image.save(stream, format="JPEG", exif=Image.Exif())
    stream.seek(0)
    normalized = decode_image(stream)
    assert normalized.mode == "RGB"
    assert not normalized.info
    with pytest.raises(ValueError, match="still JPEG or PNG"):
        decode_image(io.BytesIO(b"not an image"))
