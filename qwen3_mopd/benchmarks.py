from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class BenchmarkProblem:
    id: str
    domain: str
    prompt: str
    answer: str | None = None
    tests: str | list[str] | dict[str, Any] | None = None
    code_prefix: str = ""
    source: dict[str, Any] = field(default_factory=dict)


def load_benchmark(name: str, path: str | Path) -> list[BenchmarkProblem]:
    """Load a local benchmark JSON object, JSON array, or JSONL file."""
    benchmark = normalize_benchmark_name(name)
    records = _read_records(Path(path))
    return _ADAPTERS[benchmark](records)


def normalize_benchmark_name(name: str) -> str:
    normalized = name.strip().lower().replace("_", "-").replace(" ", "-")
    aliases = {
        "gsm8k": "gsm8k",
        "math-500": "math-500",
        "math500": "math-500",
        "mbpp": "mbpp",
        "humaneval": "humaneval",
        "human-eval": "humaneval",
        "livecodebench": "livecodebench",
        "lcb": "livecodebench",
        "aime24": "aime24",
        "aime-2024": "aime24",
        "aime25": "aime25",
        "aime-2025": "aime25",
        "amc23": "amc23",
        "amc-2023": "amc23",
    }
    try:
        return aliases[normalized]
    except KeyError as error:
        supported = ", ".join(("gsm8k", "math-500", "mbpp", "humaneval", "livecodebench", "aime24", "aime25", "amc23"))
        raise ValueError(f"unsupported benchmark {name!r}; expected one of: {supported}") from error


def _read_records(path: Path) -> list[dict[str, Any]]:
    text = path.read_text(encoding="utf-8-sig")
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        records = []
        for line_number, line in enumerate(text.splitlines(), start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"invalid JSONL at {path}:{line_number}: {error.msg}") from error
            if not isinstance(record, dict):
                raise ValueError(f"expected a JSON object at {path}:{line_number}")
            records.append(record)
        return records

    if isinstance(data, dict):
        return [data]
    if isinstance(data, list):
        if not all(isinstance(record, dict) for record in data):
            raise ValueError(f"expected every item in {path} to be a JSON object")
        return data
    raise ValueError(f"expected a JSON object, array, or JSONL in {path}")


def _adapt_gsm8k(records: list[dict[str, Any]]) -> list[BenchmarkProblem]:
    problems = []
    for index, record in enumerate(records):
        prompt = _required_string(record, "question", "gsm8k", index)
        solution = _required_string(record, "answer", "gsm8k", index)
        if "####" not in solution:
            raise ValueError(f"gsm8k record {index} has no '####' answer delimiter")
        problems.append(
            BenchmarkProblem(
                id=f"gsm8k-{index}",
                domain="math",
                prompt=prompt,
                answer=solution.rsplit("####", 1)[1].strip(),
                source=dict(record),
            )
        )
    return problems


def _adapt_math500(records: list[dict[str, Any]]) -> list[BenchmarkProblem]:
    return [
        BenchmarkProblem(
            id=f"math-500-{index}",
            domain="math",
            prompt=_required_string(record, "problem", "math-500", index),
            answer=_required_string(record, "solution", "math-500", index),
            source=dict(record),
        )
        for index, record in enumerate(records)
    ]


def _adapt_mbpp(records: list[dict[str, Any]]) -> list[BenchmarkProblem]:
    problems = []
    for index, record in enumerate(records):
        task_id = record.get("task_id")
        if task_id is None:
            raise ValueError(f"mbpp record {index} is missing required field 'task_id'")
        prompt = record.get("text", record.get("prompt"))
        if not isinstance(prompt, str):
            raise ValueError(f"mbpp record {index} requires string field 'text' or 'prompt'")
        reference_code = record.get("code")
        if not isinstance(reference_code, str):
            raise ValueError(f"mbpp record {index} requires string field 'code'")
        signature = re.search(r"^def\s+\w+\s*\([^\n]*", reference_code, re.MULTILINE)
        if signature is None:
            raise ValueError(f"mbpp record {index} has no reference function signature")
        prompt = f"{prompt}\n\nImplement this function signature:\n{signature.group(0).rstrip()}"
        tests = record.get("test_list")
        if not isinstance(tests, list) or not all(isinstance(test, str) for test in tests):
            raise ValueError(f"mbpp record {index} requires 'test_list' to be a list of strings")
        problems.append(
            BenchmarkProblem(
                id=str(task_id),
                domain="code",
                prompt=prompt,
                tests=list(tests),
                source=dict(record),
            )
        )
    return problems


def _adapt_humaneval(records: list[dict[str, Any]]) -> list[BenchmarkProblem]:
    problems = []
    for index, record in enumerate(records):
        task_id = _required_string(record, "task_id", "humaneval", index)
        prompt = _required_string(record, "prompt", "humaneval", index)
        test = _required_string(record, "test", "humaneval", index)
        entry_point = _required_string(record, "entry_point", "humaneval", index)
        imports = "\n".join(
            line
            for line in prompt.splitlines()
            if re.match(r"^(?:from\s+[\w.]+\s+import\s+|import\s+)", line)
        )
        code_prefix = f"{imports}\n\n" if imports else ""
        problems.append(
            BenchmarkProblem(
                id=task_id,
                domain="code",
                prompt=prompt,
                tests=f"{test.rstrip()}\n\ncheck({entry_point})\n",
                code_prefix=code_prefix,
                source=dict(record),
            )
        )
    return problems


def _adapt_livecodebench(records: list[dict[str, Any]]) -> list[BenchmarkProblem]:
    problems = []
    for index, record in enumerate(records):
        tests = record.get("tests")
        if not isinstance(tests, dict) or tests.get("kind") != "stdin" or not tests.get("cases"):
            raise ValueError(f"livecodebench record {index} requires normalized stdin tests")
        problems.append(BenchmarkProblem(
            id=_required_string(record, "id", "livecodebench", index),
            domain="code",
            prompt=_required_string(record, "prompt", "livecodebench", index),
            tests=tests,
            source=dict(record.get("source") or {}),
        ))
    return problems


def _required_string(
    record: dict[str, Any], key: str, benchmark: str, index: int
) -> str:
    value = record.get(key)
    if not isinstance(value, str):
        raise ValueError(f"{benchmark} record {index} requires string field {key!r}")
    return value


_ADAPTERS = {
    "gsm8k": _adapt_gsm8k,
    "math-500": _adapt_math500,
    "mbpp": _adapt_mbpp,
    "humaneval": _adapt_humaneval,
    "livecodebench": _adapt_livecodebench,
    "aime24": _adapt_math500,
    "aime25": _adapt_math500,
    "amc23": _adapt_math500,
}
