import hashlib
import os
import re
from contextlib import contextmanager
from pathlib import Path
from tempfile import NamedTemporaryFile

CHUNK = 256 * 1024
PART = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,179}\Z")


def valid_filename(name):
    return (bool(name) and name not in {".", ".."} and "/" not in name and "\\" not in name
            and all(character.isprintable() for character in name) and len(name.encode("utf-8")) <= 180)


class SizeLimit(ValueError):
    pass


class ObjectStore:
    def __init__(self, root):
        self.root = Path(root).resolve()
        self.root.mkdir(mode=0o700, parents=True, exist_ok=True)
        (self.root / ".incoming").mkdir(mode=0o700, exist_ok=True)

    def path(self, key):
        if not key or not all(PART.fullmatch(part) for part in key.split("/")):
            raise ValueError("Invalid object key.")
        return self.root / key

    @contextmanager
    def temporary(self):
        with NamedTemporaryFile(dir=self.root / ".incoming", delete=False) as output:
            path = Path(output.name)
            try:
                yield output, path
            finally:
                path.unlink(missing_ok=True)

    def put(self, key, path):
        destination = self.path(key)
        destination.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        os.link(path, destination)
        return destination

    def save(self, key, stream, limit):
        with self.temporary() as (output, path):
            digest = hashlib.sha256()
            size = 0
            while block := stream.read(CHUNK):
                size += len(block)
                if size > limit:
                    raise SizeLimit("File exceeds the size limit.")
                output.write(block)
                digest.update(block)
            output.flush()
            os.fsync(output.fileno())
            if size == 0:
                raise ValueError("Empty files cannot be uploaded.")
            self.put(key, path)
        return {"object_key": key, "digest": digest.hexdigest(), "size": size}

    def delete(self, key):
        path = self.path(key)
        path.unlink(missing_ok=True)
        for parent in path.parents:
            if parent == self.root:
                break
            try:
                parent.rmdir()
            except OSError:
                break


def checksum(path):
    with open(path, "rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()
