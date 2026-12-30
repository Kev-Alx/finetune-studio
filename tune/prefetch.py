import argparse
import os
import tempfile
import urllib.request
from pathlib import Path

from .catalog import PINNED_BASES
from .config import Settings
from .store import checksum


def prepare(root, family):
    repository, revision = PINNED_BASES[family]
    root.mkdir(parents=True, exist_ok=True)
    path = root / family
    if (path / ".revision").is_file() and (path / ".revision").read_text() == revision:
        if (path / "model.safetensors").is_file():
            return
    path.mkdir(exist_ok=True)
    if family == "mobilenet":
        import torch
        from safetensors.torch import save_file

        with tempfile.NamedTemporaryFile() as checkpoint:
            url = "https://download.pytorch.org/models/mobilenet_v3_small-047dcff4.pth"
            with urllib.request.urlopen(url, timeout=30) as source:
                checkpoint.write(source.read(16 * 1024**2))
            checkpoint.flush()
            if checksum(checkpoint.name) != revision:
                raise RuntimeError("MobileNet checkpoint digest mismatch.")
            model = torch.load(checkpoint.name, map_location="cpu", weights_only=True)
            save_file(model, path / "model.safetensors")
    else:
        from huggingface_hub import snapshot_download

        snapshot_download(repository, revision=revision, local_dir=path, max_workers=4,
                          allow_patterns=["*.json", "vocab.txt", "merges.txt", "spiece.model", "model.safetensors",
                                          "chat_template.jinja"])
    (path / ".revision").write_text(revision)


def main():
    parser = argparse.ArgumentParser(description="Download the reviewed model revisions before isolated training.")
    parser.add_argument("families", nargs="*", choices=tuple(PINNED_BASES))
    parser.add_argument("--root", type=Path, default=Settings.from_env().base_root)
    args = parser.parse_args()
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    for family in args.families or PINNED_BASES:
        prepare(args.root, family)
        print(f"Prepared {family}")


if __name__ == "__main__":
    main()
