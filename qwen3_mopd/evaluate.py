from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from .benchmarks import BenchmarkProblem, load_benchmark, normalize_benchmark_name
from .chat_types import BatchChatBackend, ChatBackend, ChatCompletion
from .code_grader import grade_python_answer
from .math_grader import grade_math_answer
from .grpo_reward import _grade_code
from .prompting import SYSTEM_PROMPTS as _SYSTEM_PROMPTS
from .siliconflow import SiliconFlowClient, SiliconFlowError


def evaluate_problem(
    problem: BenchmarkProblem,
    *,
    benchmark: str,
    backend: ChatBackend,
    model: str,
    temperature: float = 0.0,
    top_p: float = 1.0,
    max_tokens: int = 2048,
    isolate_network: bool = False,
) -> dict[str, Any]:
    completion = backend.chat(
        _messages(problem),
        model=model,
        temperature=temperature,
        top_p=top_p,
        max_tokens=max_tokens,
    )
    return _record_result(
        problem,
        completion,
        benchmark=benchmark,
        isolate_network=isolate_network,
    )


def evaluate_benchmark(
    name: str,
    problems: Sequence[BenchmarkProblem],
    *,
    backend: ChatBackend,
    model: str,
    temperature: float = 0.0,
    top_p: float = 1.0,
    max_tokens: int = 2048,
    workers: int = 4,
    batch_size: int = 64,
    isolate_network: bool = False,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    benchmark = normalize_benchmark_name(name)
    if workers < 1 or batch_size < 1:
        raise ValueError("workers and batch_size must be at least 1")

    def evaluate(problem: BenchmarkProblem) -> dict[str, Any]:
        return evaluate_problem(
            problem,
            benchmark=benchmark,
            backend=backend,
            model=model,
            temperature=temperature,
            top_p=top_p,
            max_tokens=max_tokens,
            isolate_network=isolate_network,
        )

    records: list[dict[str, Any]] = []
    if isinstance(backend, BatchChatBackend):
        for start in range(0, len(problems), batch_size):
            chunk = problems[start : start + batch_size]
            completions = backend.chat_batch(
                [_messages(problem) for problem in chunk],
                model=model,
                temperature=temperature,
                top_p=top_p,
                max_tokens=max_tokens,
            )
            if len(completions) != len(chunk):
                raise ValueError("batch backend returned the wrong number of completions")
            records.extend(
                _record_result(
                    problem,
                    completion,
                    benchmark=benchmark,
                    isolate_network=isolate_network,
                )
                for problem, completion in zip(chunk, completions)
            )
    else:
        with ThreadPoolExecutor(max_workers=workers) as executor:
            futures = [executor.submit(evaluate, problem) for problem in problems]
            for future in as_completed(futures):
                records.append(future.result())
    correct = sum(record["correct"] for record in records)
    total = len(records)
    truncated = sum(record.get("finish_reason") == "length" for record in records)
    completion_tokens = _token_total(records, "completion_tokens")
    summary = {
        "benchmark": benchmark,
        "model": model,
        "total": total,
        "correct": correct,
        "accuracy": correct / total if total else None,
        "prompt_tokens": _token_total(records, "prompt_tokens"),
        "completion_tokens": completion_tokens,
        "total_tokens": _token_total(records, "total_tokens"),
        "average_completion_tokens": completion_tokens / total if total else None,
        "truncated": truncated,
        "truncation_rate": truncated / total if total else None,
        "decoding": {
            "temperature": temperature,
            "top_p": top_p,
            "max_tokens": max_tokens,
        },
        "batch_size": batch_size,
    }
    return records, summary


def _messages(problem: BenchmarkProblem) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": _SYSTEM_PROMPTS[problem.domain]},
        {"role": "user", "content": problem.prompt},
    ]


def _record_result(
    problem: BenchmarkProblem,
    completion: ChatCompletion,
    *,
    benchmark: str,
    isolate_network: bool,
) -> dict[str, Any]:
    if problem.domain == "math":
        if problem.answer is None:
            raise ValueError(f"{problem.id}: math problem has no reference answer")
        grade = grade_math_answer(problem.answer, completion.content)
        correct = grade.correct
        validation = {
            "status": "passed" if correct else "failed",
            "method": grade.method,
            "extracted": grade.extracted,
        }
    else:
        if problem.tests is None:
            raise ValueError(f"{problem.id}: code problem has no tests")
        if isinstance(problem.tests, dict):
            grade = _grade_code(problem.code_prefix + completion.content, problem.tests, timeout_seconds=5.0)
            correct = bool(grade["correct"])
            validation = {"status": "passed" if correct else "failed", **grade}
        else:
            result = grade_python_answer(
                problem.code_prefix + completion.content,
                problem.tests,
                isolate_network=isolate_network,
            )
            correct = result.passed
            validation = {
                "status": result.status,
                "returncode": result.returncode,
                "duration_ms": result.duration_ms,
                "stdout": result.stdout,
                "stderr": result.stderr,
            }
    return {
        "id": problem.id,
        "benchmark": benchmark,
        "domain": problem.domain,
        "prompt": problem.prompt,
        "response": completion.content,
        "reasoning_content": completion.reasoning_content,
        "finish_reason": completion.finish_reason,
        "model": completion.model,
        "usage": completion.usage,
        "correct": correct,
        "validation": validation,
        "source": problem.source,
    }


def _token_total(records: list[dict[str, Any]], key: str) -> int:
    return sum(int(record["usage"].get(key, 0) or 0) for record in records)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate a chat model on local benchmarks")
    parser.add_argument(
        "--benchmark",
        action="append",
        required=True,
        metavar="NAME=PATH",
        help="repeatable: gsm8k, math-500, mbpp, humaneval, or livecodebench",
    )
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--model", required=True, help="API model ID or local model path")
    parser.add_argument("--backend", choices=("siliconflow", "vllm"), default="siliconflow")
    parser.add_argument("--tokenizer-path")
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.6)
    parser.add_argument("--max-model-len", type=int, default=4096)
    parser.add_argument("--enable-thinking", action="store_true")
    parser.add_argument("--enforce-eager", action="store_true")
    parser.add_argument("--dtype", choices=("auto", "bfloat16", "float16"), default="auto")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--max-tokens", type=int, default=2048)
    parser.add_argument("--timeout", type=float, default=120.0)
    parser.add_argument("--max-retries", type=int, default=3)
    parser.add_argument("--isolate-network", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")

    try:
        specifications = [_parse_benchmark_spec(value) for value in args.benchmark]
        names = [name for name, _ in specifications]
        if len(names) != len(set(names)):
            raise ValueError("each benchmark may only be specified once")
        output_dir = Path(args.output_dir)
        output_paths = {
            name: output_dir / f"{name}.jsonl" for name in names
        }
        summary_path = output_dir / "summary.json"
        if not args.overwrite:
            existing = [path for path in [*output_paths.values(), summary_path] if path.exists()]
            if existing:
                raise ValueError(f"output already exists: {existing[0]}; use --overwrite to replace")
        output_dir.mkdir(parents=True, exist_ok=True)
        if args.backend == "vllm":
            from .vllm_backend import VLLMChatBackend

            dtype = args.dtype
            if dtype == "auto":
                import torch

                major, _ = torch.cuda.get_device_capability()
                dtype = "bfloat16" if major >= 8 else "float16"
            client = VLLMChatBackend(
                args.model,
                tokenizer_path=args.tokenizer_path,
                dtype=dtype,
                gpu_memory_utilization=args.gpu_memory_utilization,
                max_model_len=args.max_model_len,
                enable_thinking=args.enable_thinking,
                enforce_eager=args.enforce_eager,
            )
        else:
            client = SiliconFlowClient.from_env(
                timeout_seconds=args.timeout,
                max_retries=args.max_retries,
            )
        summaries = []
        for name, data_path in specifications:
            problems = load_benchmark(name, data_path)
            if args.limit is not None:
                problems = problems[: args.limit]
            records, summary = evaluate_benchmark(
                name,
                problems,
                backend=client,
                model=args.model,
                temperature=args.temperature,
                top_p=args.top_p,
                max_tokens=args.max_tokens,
                workers=args.workers,
                batch_size=args.batch_size,
                isolate_network=args.isolate_network,
            )
            summary["backend"] = args.backend
            _write_jsonl(output_paths[name], records)
            summaries.append(summary)
            print(json.dumps(summary, ensure_ascii=False))
        summary_path.write_text(
            json.dumps(summaries, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
    except (OSError, ValueError, SiliconFlowError) as error:
        parser.exit(1, f"error: {error}\n")
    return 0


def _parse_benchmark_spec(value: str) -> tuple[str, Path]:
    name, separator, path = value.partition("=")
    if not separator or not name or not path:
        raise ValueError(f"invalid benchmark specification: {value!r}")
    return normalize_benchmark_name(name), Path(path)


def _write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as output_file:
        for record in records:
            output_file.write(json.dumps(record, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    raise SystemExit(main())
