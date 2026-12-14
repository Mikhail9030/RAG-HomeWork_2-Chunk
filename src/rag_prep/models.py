from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


class PreparedDocument(BaseModel):
    document_id: str
    text: str
    metadata: dict[str, Any] = Field(default_factory=dict)


class LoadResult(BaseModel):
    documents: list[PreparedDocument]
    total_lines: int
    invalid_lines: int
    skipped_empty: int
    errors: list[str] = Field(default_factory=list)


class QualityMetrics(BaseModel):
    score: float
    char_count: int
    word_count: int
    sentence_count: int
    alnum_ratio: float
    ends_cleanly: bool
    has_code_block: bool
    has_table: bool
    flags: list[str] = Field(default_factory=list)


class LineageInfo(BaseModel):
    document_id: str
    source: str | None = None
    char_start: int
    char_end: int
    prev_chunk_id: str | None = None
    next_chunk_id: str | None = None
    pipeline_run_id: str


class HierarchyInfo(BaseModel):
    level: int = 0
    section: str | None = None
    section_path: list[str] = Field(default_factory=list)


class ChunkMetadata(BaseModel):
    id: str
    document_id: str
    position: int
    chunk_index: int
    chunk_token_count: int
    chunk_size: int
    chunk_overlap: int
    chunking_strategy: str
    tokenizer_model: str
    embedding_model: str
    source: str | None = None
    section: str | None = None
    text_hash: str
    parent_ids: list[str] = Field(default_factory=list)
    lineage: LineageInfo
    hierarchy: HierarchyInfo
    quality: QualityMetrics
    extra: dict[str, Any] = Field(default_factory=dict)


class ChunkRecord(BaseModel):
    id: str
    text: str
    metadata: ChunkMetadata


class ValidationIssue(BaseModel):
    chunk_id: str | None = None
    document_id: str | None = None
    severity: Literal["warning", "error"]
    code: str
    message: str


class ValidationMetrics(BaseModel):
    total_chunks: int
    empty_chunks_count: int
    oversized_chunks_count: int
    undersized_chunks_count: int
    missing_metadata_count: int
    lineage_issues_count: int
    duplicate_id_count: int
    duplicate_text_count: int
    low_quality_chunks_count: int
    avg_tokens: float
    min_tokens: int
    max_tokens: int
    p95_tokens: int
    avg_quality_score: float


class ValidationReport(BaseModel):
    metrics: ValidationMetrics
    issues: list[ValidationIssue] = Field(default_factory=list)
    passed: bool


class ExportResult(BaseModel):
    chunks_json_path: str
    chunks_jsonl_path: str
    manifest_path: str
    manifest: dict[str, Any]