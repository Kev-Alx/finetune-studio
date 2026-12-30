import json
import re
import struct
import zipfile

from .catalog import TASKS

TOKENIZER_FILES = {"tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "vocab.txt", "vocab.json",
                   "merges.txt", "spiece.model", "added_tokens.json", "chat_template.jinja"}
MODEL_FILES = TOKENIZER_FILES | {"model.safetensors", "config.json", "generation_config.json", "pipeline.skops",
                                  "adapter_model.safetensors", "adapter_config.json"}
IMAGE_NAME = re.compile(r"image-[a-f0-9]{64}\.png\Z")


def allowed_file(kind, name):
    return (kind == "training" and name in MODEL_FILES
            or kind == "validation" and (name == "dataset.json" or IMAGE_NAME.fullmatch(name)))


def verify_file(name, path, size):
    if name.endswith(".safetensors"):
        with path.open("rb") as source:
            length = source.read(8)
            if len(length) != 8:
                raise ValueError("Invalid Safetensors file.")
            (header_size,) = struct.unpack("<Q", length)
            if not 2 <= header_size <= min(size - 8, 8 * 1024**2):
                raise ValueError("Invalid Safetensors header.")
            header = json.loads(source.read(header_size))
        ranges = sorted(entry["data_offsets"] for key, entry in header.items() if key != "__metadata__")
        position = 0
        for start, end in ranges:
            if not isinstance(start, int) or not isinstance(end, int) or start != position or end < start:
                raise ValueError("Invalid Safetensors offsets.")
            position = end
        if not ranges or position != size - 8 - header_size:
            raise ValueError("Incomplete Safetensors file.")
    elif name.endswith(".skops"):
        with zipfile.ZipFile(path) as archive:
            names = archive.namelist()
            if len(names) > 2000 or "schema.json" not in names or any("/" in item or "\\" in item for item in names):
                raise ValueError("Invalid skops artifact.")
            if sum(info.file_size for info in archive.infolist()) > 64 * 1024**2:
                raise ValueError("The skops artifact exceeds its budget.")
    elif name.endswith(".json"):
        with path.open(encoding="utf-8") as source:
            if not isinstance(json.load(source), dict):
                raise ValueError("Expected a JSON object.")
    elif name.endswith(".png"):
        with path.open("rb") as source:
            if source.read(8) != b"\x89PNG\r\n\x1a\n":
                raise ValueError("Expected a normalized PNG image.")


def check_manifest(job, files, entries):
    actual = {file["name"]: (file["digest"], file["size"]) for file in files}
    declared = {entry.name: (entry.digest, entry.size) for entry in entries}
    if actual != declared or len(entries) != len(declared):
        raise ValueError("The uploaded files do not match the attempt manifest.")
    task = job["request"]["task"]
    if job["kind"] == "preview":
        required, allowed = set(), set()
    elif job["kind"] == "validation":
        required, allowed = {"dataset.json"}, {name for name in actual if allowed_file("validation", name)}
    else:
        family = TASKS[task]["family"]
        required, allowed = {
            "sklearn": ({"pipeline.skops"}, {"pipeline.skops"}),
            "mobilenet": ({"model.safetensors"}, {"model.safetensors"}),
            "qwen": ({"adapter_model.safetensors", "adapter_config.json"}, MODEL_FILES - {"pipeline.skops", "model.safetensors"}),
            "t5": ({"model.safetensors", "config.json", "tokenizer.json"}, MODEL_FILES - {"pipeline.skops", "adapter_model.safetensors", "adapter_config.json"}),
            "distilbert": ({"model.safetensors", "config.json", "tokenizer.json"}, MODEL_FILES - {"pipeline.skops", "adapter_model.safetensors", "adapter_config.json"}),
        }[family]
    if not required.issubset(actual) or not set(actual).issubset(allowed):
        raise ValueError("The attempt manifest is missing required files or contains unexpected files.")


def verify_result(job, result):
    task = job["request"]["task"]
    if job["kind"] == "preview":
        if not isinstance(result.get("columns"), list) or not isinstance(result.get("rows"), list):
            raise ValueError("Expected dataset preview.")
    elif job["kind"] == "validation":
        if not isinstance(result.get("row_count"), int) or result.get("schema_version") != job["request"]["schema_version"]:
            raise ValueError("Expected validation summary.")
    elif result.get("task") != task or TASKS[task]["metric"] not in result.get("metrics", {}):
        raise ValueError("Expected metrics for the trained task.")
