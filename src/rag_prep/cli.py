from __future__ import annotations

import argparse
import sys
from pathlib import Path

from rag_prep.config import load_config
from rag_prep.flow import run_chunking_flow
from rag_prep.pipeline import run_chunking_pipeline


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="rag-prep", description="RAG data preparation CLI")
    subparsers = parser.add_subparsers(dest="command", required=True)

    chunk_parser = subparsers.add_parser("chunk", help="Split prepared documents into RAG chunks")
    chunk_parser.add_argument("--config", required=True, help="Path to YAML config file")
    chunk_parser.add_argument("--no-prefect", action="store_true", help="Run directly without Prefect")
    chunk_parser.add_argument("--input", help="Override paths.input_jsonl")
    chunk_parser.add_argument("--output-dir", help="Override paths.output_dir")
    chunk_parser.add_argument("--strict", action="store_true", help="Fail immediately on malformed input lines")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "chunk":
        config = load_config(args.config)
        if args.input:
            config.paths.input_jsonl = Path(args.input)
        if args.output_dir:
            config.paths.output_dir = Path(args.output_dir)
        if args.strict:
            config.validation.strict_loading = True

        try:
            if args.no_prefect:
                result = run_chunking_pipeline(config, prefect_used=False)
            else:
                result = run_chunking_flow(config)
        except Exception as exc:
            print(f"ERROR: {exc}", file=sys.stderr)
            return 1

        counts = result.manifest["counts"]
        print(
            f"Done: {counts['total_chunks']} chunks from {counts['documents_loaded']} docs -> "
            f"{result.chunks_jsonl_path} (manifest: {result.manifest_path})"
        )
        return 0

    return 2


if __name__ == "__main__":
    raise SystemExit(main())