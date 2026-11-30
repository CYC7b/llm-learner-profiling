"""Strict JSON IO and immutable-run helpers."""
import hashlib
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/mooccubex_gold100_2w_v1/inputs"


def reject_constant(value):
    raise ValueError(f"Non-JSON constant: {value}")


def loads(text):
    return json.loads(text, parse_constant=reject_constant)


def read_json(path):
    return loads(Path(path).read_text(encoding="utf-8"))


def read_jsonl(path):
    rows = []
    with Path(path).open(encoding="utf-8") as stream:
        for n, line in enumerate(stream, 1):
            if line.strip():
                try:
                    row = loads(line)
                    if not isinstance(row, dict):
                        raise ValueError("Expected an object")
                except ValueError as error:
                    raise ValueError(f"{path}:{n}: {error}") from error
                rows.append(row)
    return rows


def encode(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False)


def value_hash(value):
    """Stable short identifier of a JSON value (slot directory names, cache keys).

    Not an integrity record: nothing is pinned or verified against it.
    """
    return hashlib.sha256(encode(value).encode()).hexdigest()


def atomic_text(path, text):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        stream.write(text)
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)
    fd = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def write_json(path, value):
    atomic_text(path, encode(value) + "\n")


def write_jsonl(path, rows):
    atomic_text(path, "".join(encode(row) + "\n" for row in rows))


def append_jsonl(path, row):
    """Append-only ledger: earlier records are never rewritten."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as stream:
        stream.write(encode(row) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


def new_output(path):
    path = Path(path).resolve()
    for protected in (ROOT / "data", ROOT / "schemas"):
        if path == protected or protected in path.parents:
            raise ValueError("Derived output must be outside data/ and schemas/")
    path.mkdir(parents=True, exist_ok=False)
    return path


def unique_index(rows, key, name):
    result = {}
    for row in rows:
        value = row.get(key)
        if not isinstance(value, str) or not value:
            raise ValueError(f"{name}: {key} must be a nonempty string")
        if value in result:
            raise ValueError(f"{name}: duplicate {key} {value}")
        result[value] = row
    return result
