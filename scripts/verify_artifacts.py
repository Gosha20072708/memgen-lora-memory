"""Verify the supplied CPU checkpoint and v2 adapter bank against the manifest."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify():
    manifest = json.loads((ROOT / "artifacts-manifest.json").read_text(encoding="utf-8"))
    problems = []
    for item in manifest["files"]:
        path = ROOT / item["path"]
        if not path.is_file():
            problems.append(f"Missing: {item['path']}")
        elif path.stat().st_size != item["bytes"] or sha256(path) != item["sha256"]:
            problems.append(f"Checksum mismatch: {item['path']}")
    if problems:
        raise SystemExit("\n".join(problems) + "\nDownload and extract the v0.1.0 CPU pilot asset; see README.md.")
    return manifest


if __name__ == "__main__":
    manifest = verify()
    print(f"Verified {len(manifest['files'])} artifact files for {manifest['release']}.")
