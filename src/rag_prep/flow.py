from __future__ import annotations

import logging
import random
import time

from rag_prep.chunking_stages import export_chunks, load_documents, split_chunks, validate_chunks
from rag_prep.config import PipelineConfig
from rag_prep.models import ExportResult
from rag_prep.tracking import RunTracker, generate_run_id, setup_logging

logger = logging.getLogger(__name__)


def run_chunking_flow(config: PipelineConfig) -> ExportResult:
    """Запуск пайплайна через Prefect Flow (task-based execution)."""
    try:
        from prefect import flow, task  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError(
            "Prefect не установлен. Установите 'pip install -e .[orchestration]' "
            "или запустите с флагом --no-prefect."
        ) from exc

    load_task = task(name="load_documents")(load_documents)
    split_task = task(name="split_chunks")(split_chunks)
    validate_task = task(name="validate_chunks")(validate_chunks)
    export_task = task(name="export_chunks")(export_chunks)

    @flow(name=config.run.name)
    def _chunking_prefect_flow() -> ExportResult:
        setup_logging(config.logging.level)
        random.seed(config.run.seed)
        run_id = generate_run_id(config)
        start = time.perf_counter()

        with RunTracker(config, run_id) as tracker:
            load_result = load_task(config.paths.input_jsonl, config.validation.strict_loading)
            chunks = split_task(load_result.documents, config.chunking, run_id)
            report = validate_task(chunks, config.validation)
            duration_ms = (time.perf_counter() - start) * 1000.0

            export_result = export_task(
                chunks,
                load_result,
                report,
                config,
                run_id,
                duration_ms,
                True,
                tracker.mlflow_run_id,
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
                    f"Chunk validation failed. Check {export_result.manifest_path}."
                )
            return export_result

    return _chunking_prefect_flow()