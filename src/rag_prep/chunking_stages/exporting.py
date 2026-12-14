from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from rag_prep.config import PipelineConfig
from rag_prep.models import ChunkRecord, ExportResult, LoadResult, ValidationReport

logger = logging.getLogger(__name__)


def export_chunks(
    chunks: list[ChunkRecord],
    load_result: LoadResult,
    validation_report: ValidationReport,
    config: PipelineConfig,
    run_id: str,
    duration_ms: float,
    prefect_used: bool,
    mlflow_run_id: str | None = None,
) -> ExportResult:
    output_dir = Path(config.paths.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    chunks_jsonl_path = output_dir / "chunks.jsonl"
    chunks_json_path = output_dir / "chunks.json"
    manifest_path = output_dir / "manifest.json"

    serialized = [chunk.model_dump(mode="json") for chunk in chunks]

    with chunks_jsonl_path.open("w", encoding="utf-8") as handle:
        for item in serialized:
            handle.write(json.dumps(item, ensure_ascii=False) + "\n")

    with chunks_json_path.open("w", encoding="utf-8") as handle:
        json.dump(serialized, handle, ensure_ascii=False, indent=2)

    manifest: dict[str, Any] = {
        "run_id": run_id,
        "run_name": config.run.name,
        "seed": config.run.seed,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "validation_passed": validation_report.passed,
        "counts": {
            "documents_loaded": len(load_result.documents),
            "input_total_lines": load_result.total_lines,
            "input_invalid_lines": load_result.invalid_lines,
            "input_skipped_empty": load_result.skipped_empty,
            **validation_report.metrics.model_dump(mode="json"),
        },
        "config": config.model_dump(mode="json"),
        "artifacts": {
            "chunks_json": str(chunks_json_path),
            "chunks_jsonl": str(chunks_jsonl_path),
            "manifest": str(manifest_path),
        },
        "diagnostics": {
            "duration_ms": round(duration_ms, 2),
            "prefect_used": prefect_used,
            "mlflow_run_id": mlflow_run_id,
            "load_errors": load_result.errors[:50],
            "issues_count": len(validation_report.issues),
            "issues_sample": [issue.model_dump(mode="json") for issue in validation_report.issues[:50]],
        },
    }

    with manifest_path.open("w", encoding="utf-8") as handle:
        json.dump(manifest, handle, ensure_ascii=False, indent=2)

    logger.info(
        "Exported artifacts to %s (chunks=%d, manifest=%s)",
        output_dir,
        len(chunks),
        manifest_path.name,
    )
    return ExportResult(
        chunks_json_path=str(chunks_json_path),
        chunks_jsonl_path=str(chunks_jsonl_path),
        manifest_path=str(manifest_path),
        manifest=manifest,
    )