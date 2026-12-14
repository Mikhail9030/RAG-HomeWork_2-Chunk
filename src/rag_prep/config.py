from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field, model_validator


ChunkingStrategy = Literal["sentence", "paragraph", "token", "hybrid"]


class RunConfig(BaseModel):
    name: str = "rag_chunking"
    seed: int = 42


class PathsConfig(BaseModel):
    input_jsonl: Path = Path("data/prepared/documents.jsonl")
    output_dir: Path = Path("data/chunks")


class ChunkingConfig(BaseModel):
    strategy: ChunkingStrategy = "sentence"
    chunk_size: int = Field(default=220, gt=0)
    chunk_overlap: int = Field(default=40, ge=0)
    min_chunk_tokens: int = Field(default=30, ge=1)
    max_chunk_tokens: int = Field(default=280, gt=0)
    tokenizer_model: str = "text-embedding-3-small"
    embedding_model: str = "text-embedding-3-small"
    respect_section_boundaries: bool = True
    keep_headings_in_chunk: bool = True
    use_llama_index_fallback: bool = False

    @model_validator(mode="after")
    def validate_bounds(self) -> ChunkingConfig:
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("chunk_overlap must be strictly less than chunk_size")
        if self.max_chunk_tokens < self.chunk_size:
            raise ValueError("max_chunk_tokens must be >= chunk_size")
        if self.min_chunk_tokens > self.chunk_size:
            raise ValueError("min_chunk_tokens must be <= chunk_size")
        return self


class ValidationConfig(BaseModel):
    min_tokens: int = Field(default=30, ge=1)
    max_tokens: int = Field(default=280, gt=0)
    min_quality_score: float = Field(default=0.65, ge=0.0, le=1.0)
    fail_on_empty: bool = True
    strict_loading: bool = False


class TrackingConfig(BaseModel):
    mlflow_enabled: bool = False
    experiment_name: str = "rag_chunking"
    tracking_uri: str | None = None


class LoggingConfig(BaseModel):
    level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"


class PipelineConfig(BaseModel):
    run: RunConfig = Field(default_factory=RunConfig)
    paths: PathsConfig = Field(default_factory=PathsConfig)
    chunking: ChunkingConfig = Field(default_factory=ChunkingConfig)
    validation: ValidationConfig = Field(default_factory=ValidationConfig)
    tracking: TrackingConfig = Field(default_factory=TrackingConfig)
    logging: LoggingConfig = Field(default_factory=LoggingConfig)


def load_config(config_path: str | Path) -> PipelineConfig:
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")
    with path.open("r", encoding="utf-8") as handle:
        raw_data = yaml.safe_load(handle) or {}
    if not isinstance(raw_data, dict):
        raise ValueError(f"Config root must be a YAML mapping: {path}")
    return PipelineConfig.model_validate(raw_data)