from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from rag_prep.models import LoadResult, PreparedDocument

logger = logging.getLogger(__name__)


def _normalize_document(payload: dict[str, Any], line_no: int) -> PreparedDocument | None:
    raw_meta = payload.get("metadata")
    metadata: dict[str, Any] = dict(raw_meta) if isinstance(raw_meta, dict) else {}

    document_id = (
        payload.get("document_id")
        or payload.get("id")
        or metadata.get("document_id")
    )
    if not document_id or not isinstance(document_id, str):
        raise ValueError(f"Line {line_no}: missing valid string 'document_id'")

    text = payload.get("text")
    if text is None or not isinstance(text, str):
        raise ValueError(f"Line {line_no}: missing valid string 'text'")
    if not text.strip():
        return None

    for key in ("source", "title", "section"):
        if key in payload and key not in metadata and payload[key] is not None:
            metadata[key] = payload[key]

    return PreparedDocument(document_id=document_id.strip(), text=text, metadata=metadata)


def load_documents(input_jsonl: str | Path, strict: bool = False) -> LoadResult:
    path = Path(input_jsonl)
    if not path.exists():
        raise FileNotFoundError(f"Input JSONL not found: {path}")

    documents: list[PreparedDocument] = []
    errors: list[str] = []
    total_lines = 0
    invalid_lines = 0
    skipped_empty = 0

    with path.open("r", encoding="utf-8") as handle:
        for line_no, raw_line in enumerate(handle, start=1):
            if not raw_line.strip():
                continue
            total_lines += 1
            try:
                payload = json.loads(raw_line)
                if not isinstance(payload, dict):
                    raise ValueError(f"Line {line_no}: JSON object expected")
                doc = _normalize_document(payload, line_no)
            except (json.JSONDecodeError, ValueError, ValidationError) as exc:
                invalid_lines += 1
                msg = f"Line {line_no}: {exc}"
                errors.append(msg)
                if strict:
                    raise ValueError(msg) from exc
                logger.warning("Skipping invalid record — %s", msg)
                continue

            if doc is None:
                skipped_empty += 1
                msg = f"Line {line_no}: empty document text"
                if strict:
                    raise ValueError(msg)
                logger.warning("Skipping empty record — %s", msg)
                continue

            documents.append(doc)

    logger.info(
        "Loaded %d documents from %s (invalid=%d, empty=%d)",
        len(documents),
        path,
        invalid_lines,
        skipped_empty,
    )
    return LoadResult(
        documents=documents,
        total_lines=total_lines,
        invalid_lines=invalid_lines,
        skipped_empty=skipped_empty,
        errors=errors,
    )