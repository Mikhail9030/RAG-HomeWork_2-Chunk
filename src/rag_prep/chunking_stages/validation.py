from __future__ import annotations

import logging
from collections import defaultdict

from rag_prep.config import ValidationConfig
from rag_prep.models import ChunkRecord, ValidationIssue, ValidationMetrics, ValidationReport

logger = logging.getLogger(__name__)


def validate_chunks(chunks: list[ChunkRecord], config: ValidationConfig) -> ValidationReport:
    issues: list[ValidationIssue] = []
    empty_count = 0
    oversized_count = 0
    undersized_count = 0
    missing_metadata_count = 0
    lineage_issues_count = 0
    duplicate_id_count = 0
    duplicate_text_count = 0
    low_quality_count = 0

    seen_ids: set[str] = set()
    seen_hashes: set[str] = set()
    by_doc: dict[str, list[ChunkRecord]] = defaultdict(list)
    token_counts: list[int] = []
    quality_scores: list[float] = []

    for chunk in chunks:
        meta = chunk.metadata
        token_counts.append(meta.chunk_token_count)
        quality_scores.append(meta.quality.score)
        by_doc[meta.document_id].append(chunk)

        if not chunk.text.strip():
            empty_count += 1
            issues.append(
                ValidationIssue(
                    chunk_id=chunk.id,
                    document_id=meta.document_id,
                    severity="error",
                    code="empty_chunk",
                    message="Chunk text is empty",
                )
            )

        if meta.chunk_token_count > config.max_tokens:
            oversized_count += 1
            issues.append(
                ValidationIssue(
                    chunk_id=chunk.id,
                    document_id=meta.document_id,
                    severity="warning",
                    code="oversized_chunk",
                    message=f"Token count {meta.chunk_token_count} exceeds max {config.max_tokens}",
                )
            )

        if meta.chunk_token_count < config.min_tokens:
            undersized_count += 1
            issues.append(
                ValidationIssue(
                    chunk_id=chunk.id,
                    document_id=meta.document_id,
                    severity="warning",
                    code="undersized_chunk",
                    message=f"Token count {meta.chunk_token_count} is below min {config.min_tokens}",
                )
            )

        if not (meta.id and meta.document_id and meta.text_hash and meta.chunking_strategy and meta.parent_ids):
            missing_metadata_count += 1
            issues.append(
                ValidationIssue(
                    chunk_id=chunk.id,
                    document_id=meta.document_id,
                    severity="error",
                    code="missing_metadata",
                    message="One or more required metadata fields are missing",
                )
            )

        if chunk.id in seen_ids:
            duplicate_id_count += 1
            issues.append(
                ValidationIssue(
                    chunk_id=chunk.id,
                    document_id=meta.document_id,
                    severity="error",
                    code="duplicate_chunk_id",
                    message="Duplicate chunk ID detected",
                )
            )
        seen_ids.add(chunk.id)

        if meta.text_hash in seen_hashes:
            duplicate_text_count += 1
            issues.append(
                ValidationIssue(
                    chunk_id=chunk.id,
                    document_id=meta.document_id,
                    severity="warning",
                    code="duplicate_text",
                    message="Duplicate chunk text hash detected",
                )
            )
        seen_hashes.add(meta.text_hash)

        if meta.quality.score < config.min_quality_score:
            low_quality_count += 1
            issues.append(
                ValidationIssue(
                    chunk_id=chunk.id,
                    document_id=meta.document_id,
                    severity="warning",
                    code="low_quality",
                    message=f"Quality score {meta.quality.score} < {config.min_quality_score} (flags={meta.quality.flags})",
                )
            )

        if (
            meta.document_id not in meta.parent_ids
            or meta.lineage.char_start < 0
            or meta.lineage.char_end < meta.lineage.char_start
        ):
            lineage_issues_count += 1
            issues.append(
                ValidationIssue(
                    chunk_id=chunk.id,
                    document_id=meta.document_id,
                    severity="error",
                    code="lineage_invalid",
                    message="Invalid parent_ids or character offsets in lineage",
                )
            )

    # Проверка непрерывности цепочки prev_chunk_id / next_chunk_id внутри каждого документа
    for doc_id, group in by_doc.items():
        ordered = sorted(group, key=lambda c: c.metadata.position)
        for idx, chunk in enumerate(ordered):
            expected_prev = ordered[idx - 1].id if idx > 0 else None
            expected_next = ordered[idx + 1].id if idx < len(ordered) - 1 else None
            if (
                chunk.metadata.position != idx
                or chunk.metadata.lineage.prev_chunk_id != expected_prev
                or chunk.metadata.lineage.next_chunk_id != expected_next
            ):
                lineage_issues_count += 1
                issues.append(
                    ValidationIssue(
                        chunk_id=chunk.id,
                        document_id=doc_id,
                        severity="error",
                        code="lineage_chain_broken",
                        message="Broken position or prev/next chunk pointer",
                    )
                )

    sorted_tokens = sorted(token_counts)
    total = len(chunks)
    p95_idx = int(0.95 * (total - 1)) if total else 0

    metrics = ValidationMetrics(
        total_chunks=total,
        empty_chunks_count=empty_count,
        oversized_chunks_count=oversized_count,
        undersized_chunks_count=undersized_count,
        missing_metadata_count=missing_metadata_count,
        lineage_issues_count=lineage_issues_count,
        duplicate_id_count=duplicate_id_count,
        duplicate_text_count=duplicate_text_count,
        low_quality_chunks_count=low_quality_count,
        avg_tokens=round(sum(token_counts) / total, 2) if total else 0.0,
        min_tokens=sorted_tokens[0] if total else 0,
        max_tokens=sorted_tokens[-1] if total else 0,
        p95_tokens=sorted_tokens[p95_idx] if total else 0,
        avg_quality_score=round(sum(quality_scores) / total, 3) if total else 0.0,
    )

    passed = (
        (not config.fail_on_empty or empty_count == 0)
        and missing_metadata_count == 0
        and lineage_issues_count == 0
        and duplicate_id_count == 0
    )

    logger.info(
        "Validation finished (passed=%s, total=%d, empty=%d, oversized=%d, undersized=%d, low_quality=%d, avg_tokens=%.1f)",
        passed,
        metrics.total_chunks,
        metrics.empty_chunks_count,
        metrics.oversized_chunks_count,
        metrics.undersized_chunks_count,
        metrics.low_quality_chunks_count,
        metrics.avg_tokens,
    )
    return ValidationReport(metrics=metrics, issues=issues, passed=passed)