"""Validated JSON Lines helpers for labeling and evaluation data."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ValidationError


def read_jsonl(path: str | Path, model: type[BaseModel] | None = None) -> list[dict[str, Any]]:
    source = Path(path)
    records = []
    with source.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
                if not isinstance(record, dict):
                    raise ValueError("each JSON Lines record must be an object")
                if model is not None:
                    record = model.model_validate(record).model_dump(mode="json")
            except (json.JSONDecodeError, ValidationError, ValueError) as error:
                raise ValueError(f"{source}:{line_number}: {error}") from error
            records.append(record)
    return records


def write_jsonl(
    path: str | Path,
    records: list[dict[str, Any]],
    model: type[BaseModel] | None = None,
) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", encoding="utf-8", newline="\n") as stream:
        for index, record in enumerate(records, start=1):
            try:
                validated = model.model_validate(record) if model is not None else record
            except ValidationError as error:
                raise ValueError(f"{destination}: record {index}: {error}") from error
            if isinstance(validated, BaseModel):
                line = validated.model_dump_json()
            else:
                line = json.dumps(validated, ensure_ascii=False, separators=(",", ":"))
            stream.write(line + "\n")
