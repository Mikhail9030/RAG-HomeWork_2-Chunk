from __future__ import annotations

import hashlib
import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from rag_prep.config import PipelineConfig

logger = logging.getLogger(__name__)


def setup_logging(level: str = "INFO") -> None:
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
        force=True,
    )


def compute_config_hash(config: PipelineConfig) -> str:
    payload = json.dumps(config.model_dump(mode="json"), sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:12]


def generate_run_id(config: PipelineConfig) -> str:
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return f"{config.run.name}_{ts}_{compute_config_hash(config)[:8]}"


class RunTracker:
    """Логирование метрик и артефактов с опциональной интеграцией MLflow."""

    def __init__(self, config: PipelineConfig, run_id: str) -> None:
        self.config = config
        self.run_id = run_id
        self.mlflow_run_id: str | None = None
        self._mlflow: Any = None
        self._active_run: Any = None

    def __enter__(self) -> RunTracker:
        if not self.config.tracking.mlflow_enabled:
            return self
        try:
            import mlflow  # type: ignore[import-not-found]
        except ImportError:
            logger.warning("MLflow не установлен — трекинг выполнится только через логи и manifest.json")
            return self

        try:
            self._mlflow = mlflow
            if self.config.tracking.tracking_uri:
                mlflow.set_tracking_uri(self.config.tracking.tracking_uri)
            mlflow.set_experiment(self.config.tracking.experiment_name)
            self._active_run = mlflow.start_run(run_name=self.run_id)
            self.mlflow_run_id = self._active_run.info.run_id
            mlflow.log_params(
                {
                    "run_id": self.run_id,
                    "seed": self.config.run.seed,
                    "strategy": self.config.chunking.strategy,
                    "chunk_size": self.config.chunking.chunk_size,
                    "chunk_overlap": self.config.chunking.chunk_overlap,
                    "tokenizer_model": self.config.chunking.tokenizer_model,
                    "embedding_model": self.config.chunking.embedding_model,
                }
            )
        except Exception as exc:
            logger.warning("Не удалось инициализировать MLflow run: %s", exc)
            self._mlflow = None
            self._active_run = None
        return self

    def log_metrics(self, metrics: dict[str, int | float]) -> None:
        logger.info("Pipeline metrics: %s", json.dumps(metrics, ensure_ascii=False))
        if self._mlflow and self._active_run:
            try:
                self._mlflow.log_metrics({k: float(v) for k, v in metrics.items()})
            except Exception as exc:
                logger.warning("Ошибка записи метрик в MLflow: %s", exc)

    def log_artifacts(self, paths: list[str | Path]) -> None:
        if not (self._mlflow and self._active_run):
            return
        for raw_path in paths:
            path = Path(raw_path)
            if path.exists():
                try:
                    self._mlflow.log_artifact(str(path))
                except Exception as exc:
                    logger.warning("Ошибка загрузки артефакта %s в MLflow: %s", path, exc)

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        if self._mlflow and self._active_run:
            status = "FAILED" if exc_type is not None else "FINISHED"
            try:
                self._mlflow.end_run(status=status)
            except Exception as close_exc:
                logger.warning("Ошибка закрытия MLflow run: %s", close_exc)