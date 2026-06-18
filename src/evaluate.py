"""Basic retrieval and question-answering evaluation."""

from __future__ import annotations

import argparse
import csv
import json
import random
from collections import Counter
from pathlib import Path
from time import perf_counter
from typing import Any

from .config import DEFAULT_SETTINGS
from .generator import RAGGenerator
from .logger import LOGGER
from .retriever import Retriever
from .utils import normalize_for_match, write_json


def _load_samples(path: Path) -> list[dict[str, Any]]:
    files = (
        sorted(path.glob("*")) if path.is_dir() else [path]
    )
    samples: list[dict[str, Any]] = []
    for file in files:
        if not file.is_file():
            continue
        try:
            if file.suffix.lower() == ".csv":
                with file.open("r", encoding="utf-8-sig", newline="") as handle:
                    samples.extend(dict(row) for row in csv.DictReader(handle))
            elif file.suffix.lower() == ".json":
                payload = json.loads(file.read_text(encoding="utf-8"))
                if isinstance(payload, list):
                    samples.extend(item for item in payload if isinstance(item, dict))
            elif file.suffix.lower() == ".jsonl":
                for line in file.read_text(encoding="utf-8").splitlines():
                    if line.strip():
                        item = json.loads(line)
                        if isinstance(item, dict):
                            samples.append(item)
        except (OSError, json.JSONDecodeError, csv.Error) as exc:
            LOGGER.exception("评估样本读取失败，已跳过 %s: %s", file, exc)
    return samples


def _create_template(directory: Path) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / "evaluation_template.csv"
    if not target.exists():
        with target.open("w", encoding="utf-8-sig", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(
                [
                    "question",
                    "answer",
                    "relevant_doc_id",
                    "relevant_chunk_id",
                    "relevant_source",
                    "manual_score",
                    "notes",
                ]
            )
    return target


def _relevant_values(sample: dict[str, Any]) -> set[str]:
    values: set[str] = set()
    for key in ("relevant_doc_id", "relevant_chunk_id", "relevant_source"):
        raw = sample.get(key)
        if isinstance(raw, list):
            values.update(str(item).strip() for item in raw if str(item).strip())
        elif raw is not None:
            values.update(item.strip() for item in str(raw).split("|") if item.strip())
    return values


def _is_relevant(document: dict[str, Any], expected: set[str]) -> bool:
    return bool(
        expected.intersection(
            {
                str(document.get("doc_id", "")),
                str(document.get("chunk_id", "")),
                str(document.get("source", "")),
            }
        )
    )


def _char_f1(prediction: str, answer: str) -> float:
    predicted_chars = Counter(normalize_for_match(prediction))
    answer_chars = Counter(normalize_for_match(answer))
    if not predicted_chars or not answer_chars:
        return float(predicted_chars == answer_chars)
    common = sum((predicted_chars & answer_chars).values())
    precision = common / sum(predicted_chars.values())
    recall = common / sum(answer_chars.values())
    return 2 * precision * recall / (precision + recall) if common else 0.0


def evaluate(
    qa_samples_path: Path | str,
    output_path: Path | str,
    retriever: Retriever | None = None,
    max_samples: int | None = None,
    random_seed: int = 42,
) -> dict[str, Any]:
    """Evaluate retrieval and baseline answers, or create a manual template."""

    samples_path = Path(qa_samples_path)
    samples = _load_samples(samples_path) if samples_path.exists() else []
    if not samples:
        template_dir = samples_path if samples_path.suffix == "" else samples_path.parent
        template = _create_template(template_dir)
        result = {
            "status": "no_samples",
            "message": "未发现评估样本，已生成人工评估模板",
            "template": str(template),
        }
        write_json(result, output_path)
        return result

    total_sample_count = len(samples)
    if max_samples is not None:
        if max_samples <= 0:
            raise ValueError("max_samples 必须大于 0")
        if len(samples) > max_samples:
            samples = random.Random(random_seed).sample(samples, max_samples)

    active_retriever = retriever or Retriever(DEFAULT_SETTINGS.index_dir)
    generator = RAGGenerator()
    recalls = {1: [], 3: [], 5: []}
    reciprocal_ranks: list[float] = []
    exact_matches: list[float] = []
    f1_scores: list[float] = []
    latencies: list[float] = []

    for sample in samples:
        question = str(sample.get("question", "")).strip()
        if not question:
            continue
        started_at = perf_counter()
        documents = active_retriever.search(question, top_k=5, score_threshold=None)
        generated = generator.generate(question, documents)
        latencies.append(perf_counter() - started_at)

        expected_relevance = _relevant_values(sample)
        if expected_relevance:
            positions = [
                rank
                for rank, document in enumerate(documents, start=1)
                if _is_relevant(document, expected_relevance)
            ]
            for k in recalls:
                recalls[k].append(float(any(position <= k for position in positions)))
            reciprocal_ranks.append(1.0 / min(positions) if positions else 0.0)

        answer = str(sample.get("answer") or sample.get("standard_answer") or "").strip()
        if answer:
            prediction = str(generated["answer"])
            exact_matches.append(
                float(normalize_for_match(prediction) == normalize_for_match(answer))
            )
            f1_scores.append(_char_f1(prediction, answer))

    mean = lambda values: round(sum(values) / len(values), 6) if values else None
    result = {
        "status": "completed",
        "sample_count": len(samples),
        "total_sample_count": total_sample_count,
        "random_seed": random_seed if len(samples) < total_sample_count else None,
        "retrieval": {
            "Recall@1": mean(recalls[1]),
            "Recall@3": mean(recalls[3]),
            "Recall@5": mean(recalls[5]),
            "MRR": mean(reciprocal_ranks),
            "evaluated_count": len(reciprocal_ranks),
        },
        "answer": {
            "EM": mean(exact_matches),
            "character_F1": mean(f1_scores),
            "evaluated_count": len(exact_matches),
        },
        "performance": {"average_latency_seconds": mean(latencies)},
    }
    write_json(result, output_path)
    LOGGER.info("评估完成，结果已保存至 %s", output_path)
    return result


def main() -> int:
    """Run evaluation with default project paths."""

    parser = argparse.ArgumentParser(description="评估中医文献检索与问答效果")
    parser.add_argument(
        "--qa_samples_path", type=Path, default=DEFAULT_SETTINGS.qa_samples_dir
    )
    parser.add_argument(
        "--output_path",
        type=Path,
        default=DEFAULT_SETTINGS.project_root / "evaluation_results.json",
    )
    parser.add_argument(
        "--max_samples",
        type=int,
        default=None,
        help="可选：固定随机抽样的最大样本数；不填写时评估全部样本",
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    result = evaluate(
        args.qa_samples_path,
        args.output_path,
        max_samples=args.max_samples,
        random_seed=args.seed,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
