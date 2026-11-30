from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path

from .data_prep import _read_jsonl, _sha256, _write_json, _write_jsonl


def _math_record(identifier: str, problem: str, answer: object, source: dict) -> dict:
    return {
        "id": identifier,
        "domain": "math",
        "problem": problem,
        "solution": str(answer),
        "answer": str(answer),
        "source": source,
    }


def prepare(data_dir: Path, output_dir: Path) -> None:
    if output_dir.exists() and any(output_dir.iterdir()):
        raise ValueError(f"output directory is not empty: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)
    extended = data_dir / "benchmarks" / "extended"
    outputs = {}

    gsm8k = _read_jsonl(data_dir / "benchmarks" / "gsm8k-test.jsonl")
    outputs["gsm8k"] = [
        _math_record(f"gsm8k-{index}", row["question"], row["answer"], {"dataset": "openai/gsm8k", "split": "test", "revision": "3101c7d5072418e28b9008a6636bde82a006892c"})
        for index, row in enumerate(gsm8k)
    ]
    math500 = _read_jsonl(data_dir / "benchmarks" / "math500-test.jsonl")
    outputs["math-500"] = [
        _math_record(f"math-500-{index}", row["problem"], row["solution"], {"dataset": "HuggingFaceH4/MATH-500", "revision": "88adf5bae9e912ebbcb323597a5c8558911a2490"})
        for index, row in enumerate(math500)
    ]

    import pyarrow.parquet as pq

    aime24_path = next((extended / "aime24").glob("**/*.parquet"))
    aime24 = pq.read_table(aime24_path).to_pylist()
    outputs["aime24"] = [
        _math_record(f"aime24-{index}", row["problem"], row["answer"], {"dataset": "HuggingFaceH4/aime_2024", "url": row["url"], "source_id": row["id"]})
        for index, row in enumerate(aime24)
    ]
    aime25 = []
    for path in sorted((extended / "aime25").glob("*.jsonl")):
        for index, row in enumerate(_read_jsonl(path)):
            aime25.append(_math_record(f"{path.stem}-{index}", row["question"], row["answer"], {"dataset": "opencompass/AIME2025", "file": path.name}))
    outputs["aime25"] = aime25
    amc_path = next((extended / "amc23").glob("**/*.parquet"))
    amc = [row for row in pq.read_table(amc_path).to_pylist() if "2023_AMC" in row["url"]]
    outputs["amc23"] = [
        _math_record(f"amc23-{index}", row["problem"], row["answer"], {"dataset": "AI-MO/aimo-validation-amc", "url": row["url"], "source_id": row["id"]})
        for index, row in enumerate(amc)
    ]
    for name, records in outputs.items():
        _write_jsonl(output_dir / f"{name}.jsonl", records)

    livecodebench_files = sorted(
        path
        for path in (extended / "livecodebench").glob("test*.jsonl")
        if path.name == "test.jsonl" or path.name in {f"test{index}.jsonl" for index in range(2, 7)}
    )
    if len(livecodebench_files) != 6:
        raise ValueError("LiveCodeBench release_v6 requires six test shards")
    raw_inputs = [aime24_path, amc_path, *sorted((extended / "aime25").glob("*.jsonl")), *livecodebench_files]
    plus = []
    for name, path, expected in (
        ("humanevalplus", extended / "humanevalplus" / "HumanEvalPlus-v0.1.10.jsonl.gz", 164),
        ("mbppplus", extended / "mbppplus" / "MbppPlus-v0.2.0.jsonl.gz", 378),
    ):
        with gzip.open(path, "rt", encoding="utf-8") as handle:
            rows = [json.loads(line) for line in handle if line.strip()]
        if len(rows) != expected:
            raise ValueError(f"{name}: expected {expected}, found {len(rows)}")
        plus.append({"name": name, "path": str(path), "rows": len(rows), "sha256": _sha256(path), "evaluation": "official EvalPlus execution semantics required"})
        raw_inputs.append(path)

    manifest = {
        "schema_version": 1,
        "usage": "evaluation only; never use these files for training, tuning, or checkpoint selection",
        "normalized_math_outputs": [{"name": name, "path": str(output_dir / f'{name}.jsonl'), "rows": len(records), "sha256": _sha256(output_dir / f'{name}.jsonl')} for name, records in outputs.items()],
        "evalplus": plus,
        "livecodebench": {"version_tag": "release_v6", "path": str(extended / "livecodebench"), "status": "raw download; official LiveCodeBench execution semantics required"},
        "raw_inputs": [{"path": str(path), "bytes": path.stat().st_size, "sha256": _sha256(path)} for path in raw_inputs],
        "decoding_protocol": {"temperature": 0.0, "top_p": 1.0, "max_tokens": 2048, "note": "Do not compare directly with long-CoT or sampled pass@k results."},
    }
    _write_json(output_dir / "manifest.json", manifest)
    print(json.dumps({name: len(records) for name, records in outputs.items()}, sort_keys=True))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Normalize core and extended evaluation-only benchmarks")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/benchmarks/ready"))
    args = parser.parse_args(argv)
    prepare(args.data_dir, args.output_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
