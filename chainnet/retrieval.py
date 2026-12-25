"""Download of the outputs of the Batch API, and reading of the answers."""
from __future__ import annotations

import json
import os
from pathlib import Path


def _client():
    from openai import OpenAI
    return OpenAI(api_key=os.environ["OPENAI_API_KEY"])


def retrieve_results(batch_ids_path: Path | str, output_path: Path | str) -> Path:
    """Download the outputs of the completed batches listed in `batch_ids_path`
    (one id per line) and concatenate them into `output_path`."""
    batch_ids_path, output_path = Path(batch_ids_path), Path(output_path)
    client = _client()
    batch_ids = [b for b in batch_ids_path.read_text().split("\n") if b.strip()]
    print(f"Collecting results from {len(batch_ids)} batches...")
    lines = []
    for bid in batch_ids:
        batch = client.batches.retrieve(bid)
        r = batch.request_counts
        print(f"  {bid}: {batch.status}  completed={r.completed}  failed={r.failed}")
        if batch.status == "completed" and batch.output_file_id:
            content = client.files.content(batch.output_file_id).read().decode("utf-8")
            lines.extend(line for line in content.strip().split("\n") if line)
    output_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"Saved {len(lines)} results -> {output_path}")
    return output_path


def parse_batch_output(output_path: Path | str) -> dict:
    """{custom_id: answer of the model as a dict, or None if there is none}."""
    results = {}
    with open(output_path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            obj = json.loads(line)
            cid = obj["custom_id"]
            results[cid] = None
            if obj.get("error"):
                print(f"[ERROR] {cid}: {obj['error']}")
                continue
            body = obj["response"]["body"]
            text = "".join(part.get("text") or ""
                           for item in (body.get("output") or []) if item.get("type") == "message"
                           for part in (item.get("content") or []) if part.get("type") == "output_text")
            if not text.strip():
                reason = (body.get("incomplete_details") or {}).get("reason")
                print(f"[EMPTY] {cid}: status={body.get('status', '?')}, reason={reason}")
                continue
            try:
                results[cid] = json.loads(text)
            except ValueError as e:
                print(f"[PARSE ERROR] {cid}: {e}")
    print(f"Parsed {len(results)} results ({sum(v is None for v in results.values())} errors)")
    return results
