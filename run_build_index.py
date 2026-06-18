"""Command-line entry point for preprocessing data and rebuilding the FAISS index."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from src.bm25_retriever import build_bm25_index
from src.build_index import build_faiss_index
from src.config import DEFAULT_SETTINGS
from src.data_loader import load_documents, load_qa_samples
from src.logger import LOGGER
from src.preprocess import preprocess_documents
from src.splitter import split_documents


def parse_args() -> argparse.Namespace:
    """Parse index-building arguments."""

    parser = argparse.ArgumentParser(description="清洗中医文献并构建 FAISS 向量索引")
    parser.add_argument("--raw_dir", type=Path, default=DEFAULT_SETTINGS.raw_dir)
    parser.add_argument(
        "--processed_path", type=Path, default=DEFAULT_SETTINGS.documents_path
    )
    parser.add_argument("--index_dir", type=Path, default=DEFAULT_SETTINGS.index_dir)
    parser.add_argument(
        "--embedding_model", default=DEFAULT_SETTINGS.embedding_model
    )
    parser.add_argument("--chunk_size", type=int, default=DEFAULT_SETTINGS.chunk_size)
    parser.add_argument(
        "--chunk_overlap", type=int, default=DEFAULT_SETTINGS.chunk_overlap
    )
    return parser.parse_args()


def main() -> int:
    """Run loading, preprocessing, splitting, and index construction."""

    args = parse_args()
    try:
        documents = load_documents(args.raw_dir)
        if not documents:
            LOGGER.error("没有可处理的文献。请先将真实中医文献放入 %s", args.raw_dir)
            return 1
        load_qa_samples(args.raw_dir, DEFAULT_SETTINGS.qa_samples_path)
        processed = preprocess_documents(documents, args.processed_path)
        chunks_path = args.processed_path.parent / "chunks.json"
        chunks = split_documents(
            processed,
            chunk_size=args.chunk_size,
            chunk_overlap=args.chunk_overlap,
            output_path=chunks_path,
        )
        config = build_faiss_index(
            chunks,
            args.index_dir,
            args.embedding_model,
            build_parameters={
                "chunk_size": args.chunk_size,
                "chunk_overlap": args.chunk_overlap,
                "raw_dir": str(args.raw_dir),
                "processed_path": str(args.processed_path),
            },
        )
        bm25_config = build_bm25_index(chunks, args.index_dir / "bm25_index.pkl")
        print(
            f"索引构建完成：{config['document_count']} 个片段，"
            f"Embedding 维度 {config['dimension']}，"
            f"BM25 词项 {bm25_config['term_count']}，目录 {args.index_dir}"
        )
        return 0
    except Exception as exc:
        LOGGER.exception("索引构建失败: %s", exc)
        print(f"索引构建失败：{exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
