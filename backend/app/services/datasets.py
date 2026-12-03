import csv
import io
import json
import random
import re
from dataclasses import dataclass
from pathlib import Path

from .errors import Problem

MAX_UPLOAD = 2 * 1024 * 1024
MAX_ROWS = 3000
MAX_RECORD_LENGTH = 2000
TEXT_KEYS = ("text", "content", "sentence", "description", "body", "message")
WORD = re.compile(r"[^\W\d_][\w'-]*", re.UNICODE)


@dataclass(frozen=True)
class Dataset:
    name: str
    size: int
    train: tuple[str, ...]
    held_out: tuple[str, ...]

    def summary(self):
        return {
            "name": self.name,
            "bytes": self.size,
            "records": len(self.train) + len(self.held_out),
            "training_records": len(self.train),
            "evaluation_records": len(self.held_out),
            "sample": list(self.train[:3]),
        }


def text_fields(value, depth=0):
    if depth > 16:
        raise Problem("Dataset JSON is nested too deeply.")
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        preferred = [value[key] for key in TEXT_KEYS if isinstance(value.get(key), str)]
        if preferred:
            yield " ".join(preferred)
        else:
            yield from text_fields(list(value.values()), depth + 1)
    elif isinstance(value, list):
        for item in value:
            yield from text_fields(item, depth + 1)


def parse_dataset(filename: str, data: bytes) -> Dataset:
    if len(data) > MAX_UPLOAD:
        raise Problem("Dataset exceeds the 2 MiB upload limit.", 413)
    name = filename.replace("\\", "/").rsplit("/", 1)[-1][:120]
    extension = Path(name).suffix.lower()
    try:
        contents = data.decode("utf-8-sig")
        if "\x00" in contents:
            raise Problem("Dataset contains binary data.")
        if extension == ".txt":
            raw = contents.splitlines()
        elif extension == ".csv":
            raw = (record for row in csv.DictReader(io.StringIO(contents), strict=True) for record in text_fields(row))
        elif extension == ".json":
            raw = text_fields(json.loads(contents))
        elif extension == ".jsonl":
            raw = (
                record for line in contents.splitlines() if line.strip()
                for record in text_fields(json.loads(line))
            )
        else:
            raise Problem("Choose a TXT, CSV, JSON, or JSONL file.")
        records = {}
        for record in raw:
            record = record.strip()
            if not record:
                continue
            if len(record) > MAX_RECORD_LENGTH:
                raise Problem("Each record must contain at most 2,000 characters.")
            if len(records) >= MAX_ROWS and record not in records:
                raise Problem("Use at most 3,000 distinct records.")
            records[record] = None
    except (UnicodeError, json.JSONDecodeError, csv.Error, RecursionError) as exc:
        raise Problem("The file is malformed. Use UTF-8 and check the selected format.") from exc

    rows = list(records)
    if len(rows) < 5:
        raise Problem("Provide at least five distinct nonempty text records.")
    random.Random(42).shuffle(rows)
    split = max(1, round(len(rows) * 0.2))
    return Dataset(name, len(data), tuple(rows[split:]), tuple(rows[:split]))


def evaluation_sentences(dataset: Dataset):
    return [
        sentence.strip()
        for record in dataset.held_out
        for sentence in re.split(r"(?<=[.!?])\s+", record)
        if sentence.strip()
    ]
