"""Submission of a request file to the OpenAI Batch API. This spends money."""
from __future__ import annotations

import json
import os
from collections import defaultdict
from pathlib import Path

from . import config


def _client():
    from openai import OpenAI
    return OpenAI(api_key=os.environ["OPENAI_API_KEY"])


def submit_batches(jsonl_path: Path | str, batch_ids_path: Path | str,
                   chunk_size: int = config.CHUNK_SIZE) -> list[str]:
    """Submit a request file in chunks of one model each (the API takes one
    model per batch). The id of every batch is written to `batch_ids_path` as
    soon as it is created, so an interrupted submission resumes where it
    stopped, and the machine can be closed while the batches run."""
    jsonl_path, batch_ids_path = Path(jsonl_path), Path(batch_ids_path)
    client = _client()

    by_model: dict[str, list[str]] = defaultdict(list)
    for line in jsonl_path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            by_model[json.loads(line)["body"]["model"]].append(line)
    chunks = [(model, lines[i:i + chunk_size])
              for model, lines in sorted(by_model.items())
              for i in range(0, len(lines), chunk_size)]
    print(f"{sum(len(c) for _, c in chunks)} requests, {len(by_model)} model(s), {len(chunks)} chunk(s)")

    batch_ids = []
    if batch_ids_path.exists():
        batch_ids = [b for b in batch_ids_path.read_text().split("\n") if b.strip()]
    for i, (model, chunk) in enumerate(chunks[len(batch_ids):], start=len(batch_ids) + 1):
        chunk_path = jsonl_path.parent / f"batch_chunk_{i:02d}_{model}.jsonl"
        chunk_path.write_text("".join(line + "\n" for line in chunk), encoding="utf-8")
        with open(chunk_path, "rb") as f:
            batch_file = client.files.create(file=f, purpose="batch")
        batch = client.batches.create(input_file_id=batch_file.id, endpoint="/v1/responses",
                                      completion_window="24h")
        batch_ids.append(batch.id)
        batch_ids_path.write_text("\n".join(batch_ids))
        print(f"chunk {i:02d}/{len(chunks)} [{model}]: {batch.id}  {batch.status}")
    print(f"{len(batch_ids)}/{len(chunks)} chunks submitted -> {batch_ids_path}")
    return batch_ids
