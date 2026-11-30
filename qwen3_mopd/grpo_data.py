from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

from .prompting import SYSTEM_PROMPTS


def _read_jsonl(path: Path, limit: int | None) -> list[dict[str, Any]]:
    records = []
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            record = json.loads(line)
            if not isinstance(record, dict):
                raise ValueError(f"{path}:{line_number}: expected a JSON object")
            records.append(record)
            if limit is not None and len(records) >= limit:
                break
    return records


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _convert(records: list[dict[str, Any]], domain: str, split: str) -> list[dict[str, Any]]:
    converted = []
    for index, record in enumerate(records):
        if record.get("domain") != domain:
            raise ValueError(f"expected domain {domain!r}, got {record.get('domain')!r}")
        prompt = record.get("prompt")
        sample_id = record.get("id")
        if not isinstance(prompt, str) or not prompt.strip() or not isinstance(sample_id, str):
            raise ValueError(f"{sample_id or index}: invalid id or prompt")
        ground_truth = record.get("answer") if domain == "math" else record.get("tests")
        if domain == "code" and ground_truth is not None:
            ground_truth = json.dumps(ground_truth, ensure_ascii=False)
        if ground_truth is None:
            raise ValueError(f"{sample_id}: missing reward ground truth")
        converted.append(
            {
                "data_source": f"qwen3_mopd/{domain}",
                "prompt": [
                    {"role": "system", "content": SYSTEM_PROMPTS[domain]},
                    {"role": "user", "content": prompt},
                ],
                "ability": domain,
                "reward_model": {"style": "rule", "ground_truth": ground_truth},
                "extra_info": {
                    "id": sample_id,
                    "domain": domain,
                    "split": split,
                    "index": index,
                    "curriculum_tier": record.get("curriculum_tier"),
                    "curriculum_stage": record.get("curriculum_stage"),
                    "difficulty": record.get("difficulty"),
                },
            }
        )
    return converted


def _write_parquet(records: list[dict[str, Any]], path: Path) -> None:
    from datasets import Dataset

    Dataset.from_list(records).to_parquet(str(path))


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert Math/Code JSONL data to verl GRPO parquet files.")
    parser.add_argument("--domain", choices=sorted(SYSTEM_PROMPTS), required=True)
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--validation", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--train-limit", type=int)
    parser.add_argument("--validation-limit", type=int)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    if args.train_limit is not None and args.train_limit <= 0:
        parser.error("--train-limit must be positive")
    if args.validation_limit is not None and args.validation_limit <= 0:
        parser.error("--validation-limit must be positive")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    train_path = args.output_dir / "train.parquet"
    validation_path = args.output_dir / "validation.parquet"
    manifest_path = args.output_dir / "manifest.json"
    for path in (train_path, validation_path, manifest_path):
        if path.exists() and not args.overwrite:
            parser.error(f"{path} already exists; pass --overwrite to replace it")

    train = _convert(_read_jsonl(args.train, args.train_limit), args.domain, "train")
    validation = _convert(
        _read_jsonl(args.validation, args.validation_limit), args.domain, "validation"
    )
    _write_parquet(train, train_path)
    _write_parquet(validation, validation_path)
    manifest = {
        "domain": args.domain,
        "train": {"path": str(args.train), "rows": len(train), "sha256": _sha256(args.train)},
        "validation": {
            "path": str(args.validation),
            "rows": len(validation),
            "sha256": _sha256(args.validation),
        },
        "train_ids": [record["extra_info"]["id"] for record in train],
        "validation_ids": [record["extra_info"]["id"] for record in validation],
        "benchmark_test_data_included": False,
    }
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({"train": len(train), "validation": len(validation), "output_dir": str(args.output_dir)}))


if __name__ == "__main__":
    main()
