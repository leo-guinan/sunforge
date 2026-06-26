from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

from .models import Document


def parse_timestamp(value: str) -> datetime:
    if not value:
        raise ValueError("timestamp is required")
    return datetime.fromisoformat(value.replace("Z", "+00:00")).replace(tzinfo=None)


def load_jsonl(path: str | Path) -> list[Document]:
    docs: list[Document] = []
    with Path(path).open() as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            text = (row.get("text") or row.get("full_text") or "").strip()
            if not text:
                continue
            ts_raw = row.get("timestamp") or row.get("created_at")
            if not ts_raw:
                raise ValueError(f"line {line_no}: timestamp or created_at required")
            doc_id = str(row.get("id") or row.get("tweet_id") or row.get("id_str") or f"doc-{line_no}")
            docs.append(
                Document(
                    id=doc_id,
                    text=text,
                    timestamp=parse_timestamp(ts_raw),
                    url=str(row.get("url") or row.get("canonical_url") or ""),
                    author=str(row.get("author") or row.get("handle") or ""),
                    metadata={k: v for k, v in row.items() if k not in {"id", "tweet_id", "id_str", "text", "full_text", "timestamp", "created_at", "url", "canonical_url", "author", "handle"}},
                )
            )
    docs.sort(key=lambda d: d.timestamp)
    return docs


def write_json(path: str | Path, payload: dict) -> None:
    Path(path).write_text(json.dumps(payload, indent=2, ensure_ascii=False, sort_keys=True))
