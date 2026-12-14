from __future__ import annotations

import hashlib
import logging
import re
from dataclasses import dataclass, field
from typing import Literal

from rag_prep.config import ChunkingConfig
from rag_prep.models import (
    ChunkMetadata,
    ChunkRecord,
    HierarchyInfo,
    LineageInfo,
    PreparedDocument,
    QualityMetrics,
)

logger = logging.getLogger(__name__)

BlockKind = Literal["heading", "code", "table", "list", "paragraph"]

HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$")
FENCE_RE = re.compile(r"^\s*(`{3,}|~{3,})")
LIST_ITEM_RE = re.compile(r"^\s*(?:[-*+]|\d+[.)])\s+")
TABLE_ROW_RE = re.compile(r"^\s*\|.+\|\s*$")
SENTENCE_BOUNDARY_RE = re.compile(r'([.!?…]+["\'»)\]]*)(\s+)')

ABBREVIATIONS = {
    "т", "д", "п", "г", "гг", "др", "см", "рис", "табл", "стр",
    "в", "вв", "прим", "ср", "проф", "акад", "ул", "д", "кв",
    "dr", "mr", "mrs", "ms", "prof", "fig", "tab", "eq", "ref",
    "vs", "etc", "e.g", "i.e",
}


class TokenCounter:
    """Точный подсчёт токенов через tiktoken (с безопасным fallback при отсутствии пакета)."""

    def __init__(self, model_name: str) -> None:
        self.model_name = model_name
        self._encoding = None
        try:
            import tiktoken  # type: ignore[import-not-found]
        except ImportError:
            logger.warning("tiktoken не установлен — используется приближённый подсчёт токенов")
            return

        try:
            self._encoding = tiktoken.encoding_for_model(model_name)
        except KeyError:
            logger.warning("Модель '%s' не найдена в tiktoken, используется cl100k_base", model_name)
            self._encoding = tiktoken.get_encoding("cl100k_base")

    def count(self, text: str) -> int:
        if not text:
            return 0
        if self._encoding is not None:
            return len(self._encoding.encode(text))
        return max(1, int(round(len(re.findall(r"\S+", text)) * 1.3)))

    def encode(self, text: str) -> list[int] | None:
        if self._encoding is None:
            return None
        return self._encoding.encode(text)

    def decode(self, token_ids: list[int]) -> str:
        if self._encoding is None:
            raise RuntimeError("decode() requires tiktoken encoding")
        return self._encoding.decode(token_ids)


@dataclass
class SemanticBlock:
    kind: BlockKind
    text: str
    char_start: int
    char_end: int
    block_index: int
    heading_level: int = 0


@dataclass
class TextUnit:
    text: str
    char_start: int
    char_end: int
    tokens: int
    block_index: int
    kind: BlockKind
    section: str | None = None
    section_path: list[str] = field(default_factory=list)
    heading_level: int = 0


def make_text_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def make_chunk_id(document_id: str, position: int, text: str) -> str:
    digest = hashlib.sha256(f"{document_id}|{position}|{text}".encode("utf-8")).hexdigest()[:16]
    return f"chk_{digest}"


def _trim_block(text: str, raw_start: int, raw_end: int) -> tuple[str, int, int]:
    raw_slice = text[raw_start:raw_end]
    left_trim = len(raw_slice) - len(raw_slice.lstrip())
    right_trim = len(raw_slice) - len(raw_slice.rstrip())
    start = raw_start + left_trim
    end = raw_end - right_trim
    return text[start:end], start, end


def _is_table_line(line: str) -> bool:
    stripped = line.strip()
    return bool(TABLE_ROW_RE.match(stripped))


def parse_semantic_blocks(text: str) -> list[SemanticBlock]:
    """Разбивает текст на заголовки, код-блоки, таблицы, списки и абзацы."""
    lines = text.splitlines(keepends=True)
    blocks: list[SemanticBlock] = []
    offset = 0
    idx = 0

    def push_block(kind: BlockKind, start: int, end: int, heading_level: int = 0) -> None:
        cleaned, c_start, c_end = _trim_block(text, start, end)
        if not cleaned:
            return
        blocks.append(
            SemanticBlock(
                kind=kind,
                text=cleaned,
                char_start=c_start,
                char_end=c_end,
                block_index=len(blocks),
                heading_level=heading_level,
            )
        )

    while idx < len(lines):
        line = lines[idx]
        line_start = offset

        if not line.strip():
            offset += len(line)
            idx += 1
            continue

        # 1. Fenced code block (не режется внутри)
        fence_match = FENCE_RE.match(line)
        if fence_match:
            fence = fence_match.group(1)
            fence_char, fence_len = fence[0], len(fence)
            block_start = line_start
            offset += len(line)
            idx += 1
            while idx < len(lines):
                curr = lines[idx]
                offset += len(curr)
                stripped = curr.lstrip()
                idx += 1
                if stripped.startswith(fence_char * fence_len) and stripped.strip() == fence_char * len(stripped.strip()):
                    break
            push_block("code", block_start, offset)
            continue

        # 2. Markdown heading
        heading_match = HEADING_RE.match(line.rstrip("\r\n"))
        if heading_match:
            offset += len(line)
            idx += 1
            push_block("heading", line_start, offset, heading_level=len(heading_match.group(1)))
            continue

        # 3. Markdown table
        if _is_table_line(line):
            block_start = line_start
            while idx < len(lines) and _is_table_line(lines[idx]):
                offset += len(lines[idx])
                idx += 1
            push_block("table", block_start, offset)
            continue

        # 4. List block (bullet или нумерованный)
        if LIST_ITEM_RE.match(line):
            block_start = line_start
            while idx < len(lines):
                curr = lines[idx]
                if not curr.strip():
                    break
                if LIST_ITEM_RE.match(curr) or curr.startswith(("  ", "\t")):
                    offset += len(curr)
                    idx += 1
                else:
                    break
            push_block("list", block_start, offset)
            continue

        # 5. Paragraph
        block_start = line_start
        while idx < len(lines):
            curr = lines[idx]
            if (
                not curr.strip()
                or FENCE_RE.match(curr)
                or HEADING_RE.match(curr.rstrip("\r\n"))
                or _is_table_line(curr)
                or LIST_ITEM_RE.match(curr)
            ):
                break
            offset += len(curr)
            idx += 1
        push_block("paragraph", block_start, offset)

    return blocks


def _is_abbreviation_before(text: str, punct_start: int) -> bool:
    before = text[:punct_start].rstrip()
    if not before:
        return False
    token = re.split(r"[\s(\[\"'«]+", before)[-1].lower().rstrip(".")
    return token in ABBREVIATIONS


def _split_sentences_with_offsets(
    block: SemanticBlock,
    counter: TokenCounter,
    section: str | None,
    section_path: list[str],
    heading_level: int,
) -> list[TextUnit]:
    text = block.text
    units: list[TextUnit] = []
    start = 0

    for match in SENTENCE_BOUNDARY_RE.finditer(text):
        punct = match.group(1)
        if punct.startswith(".") and _is_abbreviation_before(text, match.start(1)):
            continue
        end = match.end(1)
        fragment = text[start:end].strip()
        if fragment:
            rel_start = start + (len(text[start:end]) - len(text[start:end].lstrip()))
            rel_end = rel_start + len(fragment)
            units.append(
                TextUnit(
                    text=fragment,
                    char_start=block.char_start + rel_start,
                    char_end=block.char_start + rel_end,
                    tokens=counter.count(fragment),
                    block_index=block.block_index,
                    kind=block.kind,
                    section=section,
                    section_path=list(section_path),
                    heading_level=heading_level,
                )
            )
        start = match.end(2)

    tail = text[start:].strip()
    if tail:
        rel_start = start + (len(text[start:]) - len(text[start:].lstrip()))
        rel_end = rel_start + len(tail)
        units.append(
            TextUnit(
                text=tail,
                char_start=block.char_start + rel_start,
                char_end=block.char_start + rel_end,
                tokens=counter.count(tail),
                block_index=block.block_index,
                kind=block.kind,
                section=section,
                section_path=list(section_path),
                heading_level=heading_level,
            )
        )
    return units


def _split_oversized_unit(
    unit: TextUnit,
    config: ChunkingConfig,
    counter: TokenCounter,
) -> list[TextUnit]:
    """Fallback для слишком длинных одиночных блоков (только в hybrid/token режимах)."""
    if unit.tokens <= config.max_chunk_tokens:
        return [unit]

    # Для таблиц стараемся сохранить заголовок в каждом подчанке
    if unit.kind == "table":
        rows = unit.text.splitlines()
        if len(rows) > 3:
            header = "\n".join(rows[:2])
            data_rows = rows[2:]
            result: list[TextUnit] = []
            buf: list[str] = []
            for row in data_rows:
                candidate = "\n".join([header, *buf, row])
                if buf and counter.count(candidate) > config.chunk_size:
                    text = "\n".join([header, *buf])
                    result.append(
                        TextUnit(
                            text=text,
                            char_start=unit.char_start,
                            char_end=unit.char_end,
                            tokens=counter.count(text),
                            block_index=unit.block_index,
                            kind=unit.kind,
                            section=unit.section,
                            section_path=list(unit.section_path),
                            heading_level=unit.heading_level,
                        )
                    )
                    buf = [row]
                else:
                    buf.append(row)
            if buf:
                text = "\n".join([header, *buf])
                result.append(
                    TextUnit(
                        text=text,
                        char_start=unit.char_start,
                        char_end=unit.char_end,
                        tokens=counter.count(text),
                        block_index=unit.block_index,
                        kind=unit.kind,
                        section=unit.section,
                        section_path=list(unit.section_path),
                        heading_level=unit.heading_level,
                    )
                )
            return result

    # Для списков режем по пунктам списка
    if unit.kind == "list":
        item_lines = re.split(r"(?m)(?=^\s*(?:[-*+]|\d+[.)])\s+)", unit.text)
        items = [part.strip() for part in item_lines if part.strip()]
        if len(items) > 1:
            result = []
            buf = []
            cursor = unit.char_start
            for item in items:
                candidate = "\n".join([*buf, item])
                if buf and counter.count(candidate) > config.chunk_size:
                    text = "\n".join(buf)
                    result.append(
                        TextUnit(
                            text=text,
                            char_start=cursor,
                            char_end=min(unit.char_end, cursor + len(text)),
                            tokens=counter.count(text),
                            block_index=unit.block_index,
                            kind=unit.kind,
                            section=unit.section,
                            section_path=list(unit.section_path),
                            heading_level=unit.heading_level,
                        )
                    )
                    cursor = min(unit.char_end, cursor + len(text) + 1)
                    buf = [item]
                else:
                    buf.append(item)
            if buf:
                text = "\n".join(buf)
                result.append(
                    TextUnit(
                        text=text,
                        char_start=cursor,
                        char_end=unit.char_end,
                        tokens=counter.count(text),
                        block_index=unit.block_index,
                        kind=unit.kind,
                        section=unit.section,
                        section_path=list(unit.section_path),
                        heading_level=unit.heading_level,
                    )
                )
            return result

    # Опциональный fallback через LlamaIndex SentenceSplitter
    if config.use_llama_index_fallback and unit.kind == "paragraph":
        try:
            from llama_index.core.node_parser import SentenceSplitter  # type: ignore[import-not-found]

            splitter = SentenceSplitter(
                chunk_size=config.chunk_size,
                chunk_overlap=config.chunk_overlap,
            )
            pieces = splitter.split_text(unit.text)
            if len(pieces) > 1:
                cursor = 0
                out: list[TextUnit] = []
                for piece in pieces:
                    pos = unit.text.find(piece, cursor)
                    rel_start = pos if pos != -1 else cursor
                    rel_end = rel_start + len(piece)
                    cursor = max(cursor, rel_start)
                    out.append(
                        TextUnit(
                            text=piece,
                            char_start=unit.char_start + rel_start,
                            char_end=unit.char_start + rel_end,
                            tokens=counter.count(piece),
                            block_index=unit.block_index,
                            kind=unit.kind,
                            section=unit.section,
                            section_path=list(unit.section_path),
                            heading_level=unit.heading_level,
                        )
                    )
                return out
        except ImportError:
            logger.debug("llama-index-core не установлен, используется встроенный token fallback")

    # Token-window fallback
    return _slice_by_tokens(unit, config.chunk_size, config.chunk_overlap, counter)


def _slice_by_tokens(
    unit: TextUnit,
    chunk_size: int,
    chunk_overlap: int,
    counter: TokenCounter,
) -> list[TextUnit]:
    token_ids = counter.encode(unit.text)
    if token_ids is None:
        words = unit.text.split()
        step = max(1, chunk_size - chunk_overlap)
        out: list[TextUnit] = []
        cursor = 0
        for i in range(0, len(words), step):
            piece = " ".join(words[i : i + chunk_size]).strip()
            if not piece:
                continue
            out.append(
                TextUnit(
                    text=piece,
                    char_start=unit.char_start + cursor,
                    char_end=min(unit.char_end, unit.char_start + cursor + len(piece)),
                    tokens=counter.count(piece),
                    block_index=unit.block_index,
                    kind=unit.kind,
                    section=unit.section,
                    section_path=list(unit.section_path),
                    heading_level=unit.heading_level,
                )
            )
            cursor += len(piece)
            if i + chunk_size >= len(words):
                break
        return out

    step = max(1, chunk_size - chunk_overlap)
    out = []
    search_cursor = 0
    for i in range(0, len(token_ids), step):
        window = token_ids[i : i + chunk_size]
        piece = counter.decode(window).strip()
        if not piece:
            continue
        pos = unit.text.find(piece[: min(30, len(piece))], search_cursor)
        rel_start = pos if pos != -1 else search_cursor
        rel_end = min(len(unit.text), rel_start + len(piece))
        search_cursor = max(search_cursor, rel_start)
        out.append(
            TextUnit(
                text=piece,
                char_start=unit.char_start + rel_start,
                char_end=unit.char_start + rel_end,
                tokens=len(window),
                block_index=unit.block_index,
                kind=unit.kind,
                section=unit.section,
                section_path=list(unit.section_path),
                heading_level=unit.heading_level,
            )
        )
        if i + chunk_size >= len(token_ids):
            break
    return out


def _join_units(units: list[TextUnit]) -> str:
    parts: list[str] = []
    for idx, unit in enumerate(units):
        if idx > 0:
            prev = units[idx - 1]
            sep = " " if unit.block_index == prev.block_index and unit.kind == "paragraph" else "\n\n"
            parts.append(sep)
        parts.append(unit.text)
    return "".join(parts).strip()


def _take_overlap_units(units: list[TextUnit], max_overlap_tokens: int) -> list[TextUnit]:
    if max_overlap_tokens <= 0 or len(units) <= 1:
        return []
    selected: list[TextUnit] = []
    total = 0
    # Не забираем заголовок как overlap и оставляем как минимум 1 старый unit вне overlap
    for unit in reversed(units[1:]):
        if unit.kind == "heading":
            break
        if total + unit.tokens > max_overlap_tokens:
            break
        selected.insert(0, unit)
        total += unit.tokens
    return selected


def _compute_quality(
    text: str,
    token_count: int,
    units: list[TextUnit],
    config: ChunkingConfig,
) -> QualityMetrics:
    stripped = text.strip()
    char_count = len(stripped)
    word_count = len(stripped.split())
    alnum_count = sum(ch.isalnum() for ch in stripped)
    alnum_ratio = round(alnum_count / max(char_count, 1), 3)
    has_code = any(u.kind == "code" for u in units)
    has_table = any(u.kind == "table" for u in units)
    sentence_count = max(1, len(re.findall(r"[.!?…]+(?:\s|$)", stripped)))

    ends_cleanly = bool(stripped) and (
        stripped[-1] in ".!?…:|)]\"»`'" or has_code or has_table
        or units[-1].kind in {"heading", "list"}
    )

    score = 1.0
    flags: list[str] = []

    if not stripped:
        score -= 0.5
        flags.append("empty")
    if token_count < config.min_chunk_tokens:
        score -= 0.35
        flags.append("undersized")
    if token_count > config.max_chunk_tokens:
        score -= 0.25
        flags.append("oversized")
    if not ends_cleanly:
        score -= 0.15
        flags.append("unclean_ending")

    min_ratio = 0.25 if (has_code or has_table) else 0.45
    if alnum_ratio < min_ratio:
        score -= 0.2
        flags.append("low_alnum_ratio")

    score = round(max(0.0, min(1.0, score)), 3)
    return QualityMetrics(
        score=score,
        char_count=char_count,
        word_count=word_count,
        sentence_count=sentence_count,
        alnum_ratio=alnum_ratio,
        ends_cleanly=ends_cleanly,
        has_code_block=has_code,
        has_table=has_table,
        flags=flags,
    )


def _split_document(
    doc: PreparedDocument,
    config: ChunkingConfig,
    counter: TokenCounter,
    run_id: str,
) -> list[ChunkRecord]:
    # Режим чистого token-window разбиения
    if config.strategy == "token":
        whole_unit = TextUnit(
            text=doc.text.strip(),
            char_start=0,
            char_end=len(doc.text),
            tokens=counter.count(doc.text),
            block_index=0,
            kind="paragraph",
            section=doc.metadata.get("section"),
            section_path=[doc.metadata["section"]] if doc.metadata.get("section") else [],
            heading_level=0,
        )
        raw_chunks = [
            ([u], u.text) for u in _slice_by_tokens(whole_unit, config.chunk_size, config.chunk_overlap, counter)
        ]
    else:
        blocks = parse_semantic_blocks(doc.text)
        section_stack: list[tuple[int, str]] = []
        current_section: str | None = doc.metadata.get("section")
        current_level = 0

        raw_chunks: list[tuple[list[TextUnit], str]] = []
        buffer: list[TextUnit] = []

        def flush_buffer() -> None:
            if not buffer:
                return
            joined = _join_units(buffer)
            if joined:
                raw_chunks.append((list(buffer), joined))
            buffer.clear()

        for block in blocks:
            if block.kind == "heading":
                title = HEADING_RE.match(block.text).group(2).strip()  # type: ignore[union-attr]
                while section_stack and section_stack[-1][0] >= block.heading_level:
                    section_stack.pop()
                section_stack.append((block.heading_level, title))
                current_section = title
                current_level = block.heading_level

                if config.respect_section_boundaries and buffer:
                    flush_buffer()

                if config.keep_headings_in_chunk:
                    buffer.append(
                        TextUnit(
                            text=block.text,
                            char_start=block.char_start,
                            char_end=block.char_end,
                            tokens=counter.count(block.text),
                            block_index=block.block_index,
                            kind="heading",
                            section=current_section,
                            section_path=[name for _, name in section_stack],
                            heading_level=current_level,
                        )
                    )
                continue

            sec_path = [name for _, name in section_stack]
            if config.strategy in {"sentence", "hybrid"} and block.kind == "paragraph":
                units = _split_sentences_with_offsets(block, counter, current_section, sec_path, current_level)
            else:
                units = [
                    TextUnit(
                        text=block.text,
                        char_start=block.char_start,
                        char_end=block.char_end,
                        tokens=counter.count(block.text),
                        block_index=block.block_index,
                        kind=block.kind,
                        section=current_section,
                        section_path=sec_path,
                        heading_level=current_level,
                    )
                ]

            if config.strategy == "hybrid":
                expanded: list[TextUnit] = []
                for unit in units:
                    expanded.extend(_split_oversized_unit(unit, config, counter))
                units = expanded

            for unit in units:
                if not buffer:
                    buffer.append(unit)
                    continue

                candidate_text = _join_units([*buffer, unit])
                if counter.count(candidate_text) <= config.chunk_size:
                    buffer.append(unit)
                    continue

                # Сброс текущего чанка с переносом overlap
                prev_units = list(buffer)
                raw_chunks.append((prev_units, _join_units(prev_units)))

                overlap_units = _take_overlap_units(prev_units, config.chunk_overlap)
                while overlap_units and counter.count(_join_units([*overlap_units, unit])) > config.chunk_size:
                    overlap_units.pop(0)
                buffer = [*overlap_units, unit]

        flush_buffer()

    # Pass 1: формируем стабильные ID и записи
    records: list[ChunkRecord] = []
    source = doc.metadata.get("source")
    extra_meta = {k: v for k, v in doc.metadata.items() if k not in {"source", "section"}}

    for position, (units, chunk_text) in enumerate(raw_chunks):
        chunk_id = make_chunk_id(doc.document_id, position, chunk_text)
        token_count = counter.count(chunk_text)
        lead_unit = units[-1] if units else None
        section = next((u.section for u in units if u.section), doc.metadata.get("section"))
        section_path = next((u.section_path for u in units if u.section_path), [])
        hierarchy_level = lead_unit.heading_level if lead_unit else 0
        char_start = min(u.char_start for u in units)
        char_end = max(u.char_end for u in units)

        metadata = ChunkMetadata(
            id=chunk_id,
            document_id=doc.document_id,
            position=position,
            chunk_index=position,
            chunk_token_count=token_count,
            chunk_size=config.chunk_size,
            chunk_overlap=config.chunk_overlap,
            chunking_strategy=config.strategy,
            tokenizer_model=config.tokenizer_model,
            embedding_model=config.embedding_model,
            source=str(source) if source is not None else None,
            section=section,
            text_hash=make_text_hash(chunk_text),
            parent_ids=[doc.document_id],
            lineage=LineageInfo(
                document_id=doc.document_id,
                source=str(source) if source is not None else None,
                char_start=char_start,
                char_end=char_end,
                pipeline_run_id=run_id,
            ),
            hierarchy=HierarchyInfo(
                level=hierarchy_level,
                section=section,
                section_path=section_path,
            ),
            quality=_compute_quality(chunk_text, token_count, units, config),
            extra=extra_meta,
        )
        records.append(ChunkRecord(id=chunk_id, text=chunk_text, metadata=metadata))

    # Pass 2: связываем prev_chunk_id / next_chunk_id для сквозного lineage
    for idx, record in enumerate(records):
        if idx > 0:
            record.metadata.lineage.prev_chunk_id = records[idx - 1].id
        if idx < len(records) - 1:
            record.metadata.lineage.next_chunk_id = records[idx + 1].id

    return records


def split_chunks(
    documents: list[PreparedDocument],
    config: ChunkingConfig,
    run_id: str,
) -> list[ChunkRecord]:
    counter = TokenCounter(config.tokenizer_model)
    all_chunks: list[ChunkRecord] = []
    for doc in documents:
        doc_chunks = _split_document(doc, config, counter, run_id)
        all_chunks.extend(doc_chunks)
    logger.info(
        "Split %d documents into %d chunks (strategy=%s, size=%d, overlap=%d)",
        len(documents),
        len(all_chunks),
        config.strategy,
        config.chunk_size,
        config.chunk_overlap,
    )
    return all_chunks