from __future__ import annotations

import logging
import random
import time

from rag_prep.chunking_stages import export_chunks, load_documents, split_chunks, validate_chunks
from rag_prep.config import PipelineConfig
from rag_prep.models import ExportResult
from rag_prep.tracking import RunTracker, generate_run_id, setup_logging

logger = logging.getLogger(__name__)


def run_chunking_pipeline(config: PipelineConfig, prefect_used: bool = False) -> ExportResult:
    setup_logging(config.logging.level)
    random.seed(config.run.seed)
    run_id = generate_run_id(config)
    start = time.perf_counter()

    logger.info("Starting chunking pipeline run_id=%s (prefect=%s)", run_id, prefect_used)
    with RunTracker(config, run_id) as tracker:
        load_result = load_documents(
            input_jsonl=config.paths.input_jsonl,
            strict=config.validation.strict_loading,
        )
        chunks = split_chunks(
            documents=load_result.documents,
            config=config.chunking,
            run_id=run_id,
        )
        report = validate_chunks(chunks, config.validation)
        duration_ms = (time.perf_counter() - start) * 1000.0

        export_result = export_chunks(
            chunks=chunks,
            load_result=load_result,
            validation_report=report,
            config=config,
            run_id=run_id,
            duration_ms=duration_ms,
            prefect_used=prefect_used,
            mlflow_run_id=tracker.mlflow_run_id,
        )

        tracker.log_metrics(
            {
                "documents_loaded": len(load_result.documents),
                "total_chunks": report.metrics.total_chunks,
                "empty_chunks_count": report.metrics.empty_chunks_count,
                "oversized_chunks_count": report.metrics.oversized_chunks_count,
                "undersized_chunks_count": report.metrics.undersized_chunks_count,
                "low_quality_chunks_count": report.metrics.low_quality_chunks_count,
                "avg_tokens": report.metrics.avg_tokens,
                "avg_quality_score": report.metrics.avg_quality_score,
                "duration_ms": round(duration_ms, 2),
            }
        )
        tracker.log_artifacts(
            [
                export_result.chunks_json_path,
                export_result.chunks_jsonl_path,
                export_result.manifest_path,
            ]
        )

        if not report.passed:
            raise RuntimeError(
                f"Chunk validation failed with {len(report.issues)} issue(s). "
                f"See {export_result.manifest_path} for details."
            )

        return export_result