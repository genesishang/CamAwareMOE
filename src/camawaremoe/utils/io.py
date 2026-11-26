"""JSONL read/write (one JSON object per line)."""

import json
from pathlib import Path


def read_jsonl(path):
    """All rows of a JSONL file, or [] if it doesn't exist."""
    path = Path(path)
    if not path.exists():
        return []
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path, rows):
    """Write rows atomically (temp file + rename), so readers never see a partial file."""
    tmp = Path(path).with_suffix(".tmp")
    with open(tmp, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    tmp.replace(path)
