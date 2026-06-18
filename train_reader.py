"""Fine-tune an extractive QA Reader on prepared TCM QA samples."""

from __future__ import annotations

import argparse
import inspect
import json
import os
from pathlib import Path
from typing import Any

# This project fine-tunes a PyTorch QA model. Some environments contain a
# partial TensorFlow/Keras installation; without these flags, importing Trainer
# may try to import broken TF modules and fail before training starts.
os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("USE_FLAX", "0")

import torch
from torch.utils.data import Dataset

from src.config import DEFAULT_SETTINGS
from src.utils import read_json, write_json


DEFAULT_MODEL = "hfl/chinese-macbert-base"
FALLBACK_MODEL_HINT = "google-bert/bert-base-chinese"


class ReaderQADataset(Dataset):
    """Torch dataset for tokenized extractive QA features."""

    def __init__(self, features: dict[str, list[Any]]) -> None:
        self.features = features
        self.length = len(features["input_ids"])

    def __len__(self) -> int:
        return self.length

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        return {
            key: torch.tensor(values[index], dtype=torch.long)
            for key, values in self.features.items()
        }


def load_reader_examples(path: Path | str) -> list[dict[str, Any]]:
    """Load prepared Reader examples from JSON."""

    payload = read_json(path)
    if not isinstance(payload, list):
        raise ValueError(f"Reader 数据文件必须是 JSON 数组: {path}")
    return [item for item in payload if isinstance(item, dict)]


def prepare_train_features(
    examples: list[dict[str, Any]],
    tokenizer: Any,
    max_length: int = 384,
    stride: int = 128,
) -> dict[str, list[Any]]:
    """Tokenize examples and map character answer spans to token spans."""

    tokenized = tokenizer(
        [example["question"] for example in examples],
        [example["context"] for example in examples],
        truncation="only_second",
        max_length=max_length,
        stride=stride,
        return_overflowing_tokens=True,
        return_offsets_mapping=True,
        padding="max_length",
    )
    sample_mapping = tokenized.pop("overflow_to_sample_mapping")
    offset_mapping = tokenized.pop("offset_mapping")
    start_positions: list[int] = []
    end_positions: list[int] = []

    for feature_index, offsets in enumerate(offset_mapping):
        input_ids = tokenized["input_ids"][feature_index]
        cls_index = (
            input_ids.index(tokenizer.cls_token_id)
            if tokenizer.cls_token_id in input_ids
            else 0
        )
        sequence_ids = tokenized.sequence_ids(feature_index)
        sample_index = sample_mapping[feature_index]
        answers = examples[sample_index]["answers"]
        answer_text = str(answers["text"][0])
        start_char = int(answers["answer_start"][0])
        end_char = start_char + len(answer_text)

        token_start_index = 0
        while (
            token_start_index < len(sequence_ids)
            and sequence_ids[token_start_index] != 1
        ):
            token_start_index += 1

        token_end_index = len(input_ids) - 1
        while token_end_index >= 0 and sequence_ids[token_end_index] != 1:
            token_end_index -= 1

        if (
            token_start_index >= len(offsets)
            or token_end_index < 0
            or offsets[token_start_index][0] > start_char
            or offsets[token_end_index][1] < end_char
        ):
            start_positions.append(cls_index)
            end_positions.append(cls_index)
            continue

        while (
            token_start_index < len(offsets)
            and offsets[token_start_index][0] <= start_char
        ):
            token_start_index += 1
        start_positions.append(token_start_index - 1)

        while token_end_index >= 0 and offsets[token_end_index][1] >= end_char:
            token_end_index -= 1
        end_positions.append(token_end_index + 1)

    tokenized["start_positions"] = start_positions
    tokenized["end_positions"] = end_positions
    return {key: list(value) for key, value in tokenized.items()}


def _training_arguments(
    output_dir: Path,
    report_dir: Path,
    epochs: float,
    batch_size: int,
    learning_rate: float,
    seed: int,
    fp16: bool,
    do_eval: bool,
) -> Any:
    """Build TrainingArguments while handling Transformers naming changes."""

    from transformers import TrainingArguments

    kwargs: dict[str, Any] = {
        "output_dir": str(output_dir),
        "overwrite_output_dir": True,
        "per_device_train_batch_size": batch_size,
        "per_device_eval_batch_size": batch_size,
        "gradient_accumulation_steps": 2,
        "learning_rate": learning_rate,
        "num_train_epochs": epochs,
        "weight_decay": 0.01,
        "logging_dir": str(report_dir / "logs"),
        "logging_steps": 50,
        "save_strategy": "epoch",
        "save_total_limit": 2,
        "fp16": fp16,
        "seed": seed,
        "report_to": [],
    }
    strategy_name = (
        "eval_strategy"
        if "eval_strategy" in inspect.signature(TrainingArguments).parameters
        else "evaluation_strategy"
    )
    kwargs[strategy_name] = "epoch" if do_eval else "no"
    return TrainingArguments(**kwargs)


def load_tokenizer_and_model(
    model_name: str,
    fallback_model: str | None = FALLBACK_MODEL_HINT,
) -> tuple[Any, Any, str]:
    """Load the base Reader model, falling back when .bin loading is blocked.

    Recent Transformers versions refuse to load ``pytorch_model.bin`` with
    torch<2.6 because of CVE-2025-32434. Some Chinese backbone models only ship
    .bin weights. A safetensors-capable fallback keeps the training command
    runnable in existing course environments without forcing a PyTorch upgrade.
    """

    candidates = [model_name]
    if fallback_model and fallback_model not in candidates:
        candidates.append(fallback_model)

    errors: list[str] = []
    for candidate in candidates:
        try:
            from transformers import AutoModelForQuestionAnswering, AutoTokenizer

            tokenizer = AutoTokenizer.from_pretrained(candidate, use_fast=True)
            model = AutoModelForQuestionAnswering.from_pretrained(candidate)
            if candidate != model_name:
                print(
                    "WARNING: 默认 Reader 基座模型加载失败，已自动切换到 "
                    f"{candidate}。如需坚持使用 {model_name}，请升级 torch>=2.6 "
                    "或准备 safetensors 格式本地模型。"
                )
            return tokenizer, model, candidate
        except Exception as exc:
            errors.append(f"{candidate}: {exc}")

    raise RuntimeError(
        "Reader 基座模型加载失败。已尝试模型："
        + "; ".join(errors)
        + "。可升级 torch>=2.6，或使用 --model_name 指定包含 model.safetensors 的本地/远程模型。"
    )


def parse_args() -> argparse.Namespace:
    """Parse training arguments."""

    parser = argparse.ArgumentParser(description="微调中医抽取式 Reader 模型")
    parser.add_argument("--model_name", default=DEFAULT_MODEL)
    parser.add_argument(
        "--fallback_model",
        default=FALLBACK_MODEL_HINT,
        help="默认模型加载失败时自动切换的 safetensors 兼容模型；设为空字符串可关闭",
    )
    parser.add_argument(
        "--no_fallback_model",
        action="store_true",
        help="Disable fallback model loading. Prefer this over --fallback_model \"\" on Windows.",
    )
    parser.add_argument(
        "--data_dir",
        type=Path,
        default=DEFAULT_SETTINGS.reader_data_dir,
        help="包含 train.json/dev.json/test.json 的 Reader 数据目录",
    )
    parser.add_argument("--train_file", type=Path, default=None)
    parser.add_argument("--dev_file", type=Path, default=None)
    parser.add_argument("--output_dir", type=Path, default=Path(DEFAULT_SETTINGS.reader_model))
    parser.add_argument(
        "--report_dir",
        type=Path,
        default=DEFAULT_SETTINGS.project_root / "report_assets" / "reader_training",
    )
    parser.add_argument("--epochs", type=float, default=2)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--learning_rate", type=float, default=2e-5)
    parser.add_argument("--max_length", type=int, default=384)
    parser.add_argument("--stride", type=int, default=128)
    parser.add_argument("--max_answer_length", type=int, default=80)
    parser.add_argument("--n_best_size", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--dry_run",
        action="store_true",
        help="Only validate paths and print environment info; do not load models or train.",
    )
    return parser.parse_args()


def main() -> int:
    """Run Reader fine-tuning."""

    args = parse_args()
    train_file = args.train_file or args.data_dir / "train.json"
    dev_file = args.dev_file or args.data_dir / "dev.json"
    print("[ReaderTrain] start", flush=True)
    print(f"[ReaderTrain] python model={args.model_name}", flush=True)
    print(f"[ReaderTrain] data_dir={args.data_dir}", flush=True)
    print(f"[ReaderTrain] train_file={train_file}", flush=True)
    print(f"[ReaderTrain] dev_file={dev_file}", flush=True)
    print(f"[ReaderTrain] output_dir={args.output_dir}", flush=True)
    if not train_file.exists():
        raise FileNotFoundError(
            f"训练集不存在: {train_file}。请先运行 python scripts/prepare_reader_data.py"
        )
    if args.dry_run:
        print("[ReaderTrain] dry_run passed; skip model loading and training.", flush=True)
        return 0

    from transformers import set_seed

    set_seed(args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.report_dir.mkdir(parents=True, exist_ok=True)

    tokenizer, model, actual_model_name = load_tokenizer_and_model(
        args.model_name,
        fallback_model=None
        if args.no_fallback_model
        else (str(args.fallback_model).strip() or None),
    )

    train_examples = load_reader_examples(train_file)
    dev_examples = load_reader_examples(dev_file) if dev_file.exists() else []
    train_features = prepare_train_features(
        train_examples, tokenizer, max_length=args.max_length, stride=args.stride
    )
    dev_features = (
        prepare_train_features(
            dev_examples, tokenizer, max_length=args.max_length, stride=args.stride
        )
        if dev_examples
        else None
    )

    train_dataset = ReaderQADataset(train_features)
    eval_dataset = ReaderQADataset(dev_features) if dev_features else None
    fp16 = bool(torch.cuda.is_available())
    training_args = _training_arguments(
        args.output_dir,
        args.report_dir,
        args.epochs,
        args.batch_size,
        args.learning_rate,
        args.seed,
        fp16,
        do_eval=eval_dataset is not None,
    )

    print("[ReaderTrain] importing HuggingFace Trainer...", flush=True)
    from transformers import Trainer

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        tokenizer=tokenizer,
    )
    train_result = trainer.train()
    trainer.save_model(str(args.output_dir))
    tokenizer.save_pretrained(str(args.output_dir))
    trainer.state.save_to_json(str(args.report_dir / "trainer_state.json"))

    args_dict = json.loads(json.dumps(training_args.to_dict(), default=str))
    write_json(args_dict, args.report_dir / "training_args.json")
    summary = {
        "model_name": actual_model_name,
        "requested_model_name": args.model_name,
        "data_dir": str(args.data_dir),
        "train_file": str(train_file),
        "dev_file": str(dev_file),
        "output_dir": str(args.output_dir),
        "train_examples": len(train_examples),
        "dev_examples": len(dev_examples),
        "train_features": len(train_dataset),
        "dev_features": len(eval_dataset) if eval_dataset else 0,
        "max_length": args.max_length,
        "stride": args.stride,
        "max_answer_length": args.max_answer_length,
        "n_best_size": args.n_best_size,
        "fp16": fp16,
        "train_metrics": train_result.metrics,
    }
    write_json(summary, args.report_dir / "reader_train_summary.json")
    print(json.dumps(summary, ensure_ascii=False, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
