from __future__ import annotations

import argparse
import base64
import concurrent.futures
import gzip
import hashlib
import heapq
import json
import math
import random
import re
import struct
import subprocess
import sys
import unicodedata
import urllib.request
import warnings
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable

from .code_grader import grade_python_answer
from .code_sandbox import run_python_tests
from .math_grader import extract_math_answer, grade_math_answer

SEED = 20261101
MATH_SOURCES = {"aops_forum", "amc_aime", "cn_k12", "olympiads"}
REQUIRED_FIELDS = {"id", "domain", "prompt", "response", "source"}
MINHASH_SIZE = 64
BAND_SIZE = 4
BAND_COUNT = MINHASH_SIZE // BAND_SIZE
DEDUP_THRESHOLD = 0.90
LEAKAGE_THRESHOLD = 0.80

FILES = [
    {
        "path": "raw/numinamath-cot-train-00000-of-00005.parquet",
        "url": "https://www.modelscope.cn/api/v1/datasets/AI-MO/NuminaMath-CoT/repo/?Revision=1e997dc9e012c163ba38548a953591cc0f63bea5&FilePath=data/train-00000-of-00005.parquet",
        "sha256": "25c0fa2ca96dd8078470ad1bbc439d0d211fd8b7d22e04abf7f61e9be9bf9ec3",
        "kind": "bytes",
    },
    {
        "path": "raw/taco-train-00000-of-00009.parquet",
        "url": "https://www.modelscope.cn/api/v1/datasets/BAAI/TACO/repo/?Revision=ea599366bdb3a8d205e6bb52298710462b5b5119&FilePath=ALL/train-00000-of-00009.parquet",
        "sha256": "bee336c14dda183b1f700d54a149173418c7b3def295666159dd72c32aa8b326",
        "kind": "bytes",
    },
    {
        "path": "raw/taco-train-00001-of-00009.parquet",
        "url": "https://www.modelscope.cn/api/v1/datasets/BAAI/TACO/repo/?Revision=ea599366bdb3a8d205e6bb52298710462b5b5119&FilePath=ALL/train-00001-of-00009.parquet",
        "sha256": "1934cd4c4e8784bfc231b0294326a308dc2b7abf5e3c7f17622ece10ae8d8b56",
        "kind": "bytes",
    },
    {
        "path": "raw/taco-train-00002-of-00009.parquet",
        "url": "https://www.modelscope.cn/api/v1/datasets/BAAI/TACO/repo/?Revision=ea599366bdb3a8d205e6bb52298710462b5b5119&FilePath=ALL/train-00002-of-00009.parquet",
        "sha256": "1ad70829b190935c6cbded92d013b9b1fc10cd154dc0814c929716a1ea9ad1ae",
        "kind": "bytes",
    },
    {
        "path": "benchmarks/gsm8k-test.jsonl",
        "url": "https://api.github.com/repos/openai/grade-school-math/contents/grade_school_math/data/test.jsonl?ref=3101c7d5072418e28b9008a6636bde82a006892c",
        "sha256": "3730d312f6e3440559ace48831e51066acaca737f6eabec99bccb9e4b3c39d14",
        "kind": "github_contents",
    },
    {
        "path": "benchmarks/math500-test.jsonl",
        "url": "https://www.modelscope.cn/api/v1/datasets/HuggingFaceH4/MATH-500/repo/?Revision=88adf5bae9e912ebbcb323597a5c8558911a2490&FilePath=test.jsonl",
        "sha256": "35dc41080a3680858b27fa7e0533d2d547825316fc5dafe5d316f4ccc5a06132",
        "kind": "bytes",
    },
    {
        "path": "benchmarks/mbpp-all.jsonl",
        "url": "https://api.github.com/repos/google-research/google-research/contents/mbpp/mbpp.jsonl?ref=83f1e7b59e762648c953de751d31f75720683622",
        "sha256": "ccf64ceae9c5403bf50a044cb6d505bfd2a2963ee58338ba268fd65beab92a9f",
        "kind": "github_contents",
    },
    {
        "path": "benchmarks/HumanEval.jsonl.gz",
        "url": "https://api.github.com/repos/openai/human-eval/contents/data/HumanEval.jsonl.gz?ref=b9453e8f1865df0a0057a1383767caa400acfbcf",
        "sha256": "b796127e635a67f93fb35c04f4cb03cf06f38c8072ee7cee8833d7bee06979ef",
        "kind": "github_contents",
    },
]

SOURCE_METADATA = {
    "math": {
        "dataset": "AI-MO/NuminaMath-CoT",
        "dataset_url": "https://www.modelscope.cn/datasets/AI-MO/NuminaMath-CoT",
        "upstream_url": "https://huggingface.co/datasets/AI-MO/NuminaMath-CoT",
        "revision": "1e997dc9e012c163ba38548a953591cc0f63bea5",
        "license": "Apache-2.0",
        "license_url": "https://www.apache.org/licenses/LICENSE-2.0",
        "split": "train",
    },
    "code": {
        "dataset": "BAAI/TACO",
        "dataset_url": "https://www.modelscope.cn/datasets/BAAI/TACO",
        "upstream_url": "https://huggingface.co/datasets/BAAI/TACO",
        "repository_url": "https://github.com/FlagOpen/TACO",
        "revision": "ea599366bdb3a8d205e6bb52298710462b5b5119",
        "license": "Apache-2.0; upstream materials also include MIT and CC-BY-4.0 as described by the dataset card",
        "license_url": "https://www.apache.org/licenses/LICENSE-2.0",
        "split": "train",
    },
}

BENCHMARK_METADATA = {
    "gsm8k": {
        "url": "https://github.com/openai/grade-school-math",
        "revision": "3101c7d5072418e28b9008a6636bde82a006892c",
        "file": "grade_school_math/data/test.jsonl",
        "license": "MIT",
    },
    "math-500": {
        "url": "https://www.modelscope.cn/datasets/HuggingFaceH4/MATH-500",
        "upstream_url": "https://huggingface.co/datasets/HuggingFaceH4/MATH-500",
        "revision": "88adf5bae9e912ebbcb323597a5c8558911a2490",
        "file": "test.jsonl",
        "license": "Apache-2.0 (ModelScope dataset metadata)",
    },
    "mbpp": {
        "url": "https://github.com/google-research/google-research/tree/master/mbpp",
        "revision": "83f1e7b59e762648c953de751d31f75720683622",
        "file": "mbpp/mbpp.jsonl (all 974 rows, used only for exclusion)",
        "license": "Apache-2.0 (repository)",
    },
    "humaneval": {
        "url": "https://github.com/openai/human-eval",
        "revision": "b9453e8f1865df0a0057a1383767caa400acfbcf",
        "file": "data/HumanEval.jsonl.gz",
        "license": "MIT",
    },
}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def _write_jsonl(path: Path, records: Iterable[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")


def _write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _download(data_dir: Path) -> None:
    for item in FILES:
        destination = data_dir / item["path"]
        if destination.exists() and _sha256(destination) == item["sha256"]:
            print(f"verified {destination}")
            continue
        destination.parent.mkdir(parents=True, exist_ok=True)
        request = urllib.request.Request(item["url"], headers={"User-Agent": "qwen3-mopd-data-prep"})
        with urllib.request.urlopen(request, timeout=120) as response:
            payload = response.read()
        if item["kind"] == "github_contents":
            payload = base64.b64decode(json.loads(payload)["content"])
        actual = hashlib.sha256(payload).hexdigest()
        if actual != item["sha256"]:
            raise ValueError(f"SHA-256 mismatch for {item['url']}: {actual}")
        temporary = destination.with_suffix(destination.suffix + ".tmp")
        temporary.write_bytes(payload)
        temporary.replace(destination)
        print(f"downloaded {destination} ({len(payload)} bytes)")


def _normalize(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).lower()
    return " ".join(re.findall(r"\w+", text, flags=re.UNICODE))


def _shingles(text: str, width: int = 5) -> frozenset[tuple[str, ...]]:
    tokens = tuple(_normalize(text).split())
    if not tokens:
        return frozenset()
    if len(tokens) < width:
        return frozenset((tokens,))
    return frozenset(tokens[index:index + width] for index in range(len(tokens) - width + 1))


def _hash64(value: bytes) -> int:
    return struct.unpack("<Q", hashlib.blake2b(value, digest_size=8).digest())[0]


def _minhash(shingles: frozenset[tuple[str, ...]]) -> tuple[int, ...]:
    if not shingles:
        return (0,) * MINHASH_SIZE
    encoded = ["\x1f".join(shingle).encode("utf-8") for shingle in shingles]
    base_hashes = [_hash64(value) for value in encoded]
    values = []
    for index in range(MINHASH_SIZE):
        a = index * 0x9E3779B185EBCA87 + 1
        b = index * 0xC2B2AE3D27D4EB4F + 0x165667B19E3779F9
        values.append(min(((((a * base) & 0xFFFFFFFFFFFFFFFF) ^ b) & 0xFFFFFFFFFFFFFFFF) for base in base_hashes))
    return tuple(values)


def _similarity(left: frozenset[tuple[str, ...]], right: frozenset[tuple[str, ...]]) -> float:
    if not left or not right:
        return 0.0
    intersection = len(left & right)
    if not intersection:
        return 0.0
    jaccard = intersection / len(left | right)
    containment = intersection / min(len(left), len(right)) if min(len(left), len(right)) >= 4 else 0.0
    return max(jaccard, containment)


class SimilarityIndex:
    def __init__(self, threshold: float):
        self.threshold = threshold
        self.exact: dict[str, str] = {}
        self.records: dict[str, tuple[frozenset[tuple[str, ...]], tuple[int, ...]]] = {}
        self.bands: dict[tuple[int, int], set[str]] = defaultdict(set)

    def add(self, identifier: str, text: str) -> None:
        normalized = _normalize(text)
        shingles = _shingles(text)
        signature = _minhash(shingles)
        self.exact.setdefault(normalized, identifier)
        self.records[identifier] = (shingles, signature)
        for band in range(BAND_COUNT):
            key = (band, _hash64(struct.pack("<4Q", *signature[band * BAND_SIZE:(band + 1) * BAND_SIZE])))
            self.bands[key].add(identifier)

    def match(self, text: str) -> tuple[str, float, str] | None:
        normalized = _normalize(text)
        if normalized in self.exact:
            return self.exact[normalized], 1.0, "exact"
        shingles = _shingles(text)
        signature = _minhash(shingles)
        candidates: set[str] = set()
        for band in range(BAND_COUNT):
            key = (band, _hash64(struct.pack("<4Q", *signature[band * BAND_SIZE:(band + 1) * BAND_SIZE])))
            candidates.update(self.bands.get(key, ()))
        best: tuple[str, float, str] | None = None
        for identifier in sorted(candidates):
            score = _similarity(shingles, self.records[identifier][0])
            if score >= self.threshold and (best is None or score > best[1]):
                best = identifier, score, "approximate"
        return best


def _stable_key(seed: int, domain: str, filename: str, row: int) -> int:
    return _hash64(f"{seed}\0{domain}\0{filename}\0{row}".encode("utf-8"))


def _scalar_answer(answer: str) -> bool:
    if not answer or len(answer) > 128 or any(token in answer for token in (",", ";", ":", "=", "%", "\\pm", "\\ldots", "\\infty", "\\text", "\\begin", "\\left\\{", "\\right\\}")):
        return False
    residue = answer
    for command in ("\\dfrac", "\\tfrac", "\\frac", "\\sqrt", "\\left", "\\right", "\\cdot", "\\times", "\\pi"):
        residue = residue.replace(command, "")
    residue = residue.replace("{", "").replace("}", "").replace("$", "")
    return bool(re.fullmatch(r"[A-Za-z0-9_+\-*/^(). ]+", residue)) and any(character.isdigit() for character in residue)


def _math_record(raw: dict[str, Any], filename: str, row: int, allowed_sources: set[str] = MATH_SOURCES) -> dict[str, Any] | None:
    problem = raw["problem"].strip()
    solution = raw["solution"].strip()
    if raw["source"] not in allowed_sources:
        return None
    if not (40 <= len(problem) <= 6000 and 40 <= len(solution) <= 12000):
        return None
    if any(token in problem + solution for token in ("[asy]", "<image>", "<img", "http://", "https://")):
        return None
    if "\\boxed" not in solution:
        return None
    answer = extract_math_answer(solution)
    if answer is None or not _scalar_answer(answer):
        return None
    try:
        grade = grade_math_answer(answer, solution)
    except Exception:
        return None
    if not grade.correct:
        return None
    source = dict(SOURCE_METADATA["math"])
    source.update({"file": filename, "row": row, "raw_id": f"{filename}:{row}", "upstream_source": raw["source"]})
    return {
        "domain": "math",
        "prompt": problem,
        "response": solution,
        "answer": answer,
        "source": source,
        "validation": {"status": "passed", "grader": "qwen3_mopd.math_grader.grade_math_answer", "method": grade.method, "extracted": grade.extracted},
    }


def _math_candidates(data_dir: Path, seed: int, pool_size: int) -> tuple[list[dict[str, Any]], Counter]:
    import pyarrow.parquet as pq

    counts: Counter = Counter()
    heap: list[tuple[int, int, dict[str, Any]]] = []
    filename = "numinamath-cot-train-00000-of-00005.parquet"
    path = data_dir / "raw" / filename
    parquet = pq.ParquetFile(path)
    row = 0
    for batch in parquet.iter_batches(batch_size=1024):
        for raw in batch.to_pylist():
            counts["raw_rows"] += 1
            record = _math_record(raw, filename, row)
            if record is None:
                counts["basic_filter_rejected"] += 1
            else:
                counts["basic_eligible"] += 1
                key = _stable_key(seed, "math", filename, row)
                item = (-key, row, record)
                if len(heap) < pool_size:
                    heapq.heappush(heap, item)
                elif key < -heap[0][0]:
                    heapq.heapreplace(heap, item)
            row += 1
    counts["candidate_pool"] = len(heap)
    records = [item[2] for item in heap]
    records.sort(key=lambda record: _stable_key(seed, "math", record["source"]["file"], record["source"]["row"]))
    return records, counts


def _load_benchmarks(data_dir: Path, domain: str) -> list[tuple[str, str]]:
    items: list[tuple[str, str]] = []
    if domain == "math":
        for name, filename, field in (("gsm8k", "gsm8k-test.jsonl", "question"), ("math-500", "math500-test.jsonl", "problem")):
            for index, record in enumerate(_read_jsonl(data_dir / "benchmarks" / filename)):
                items.append((f"{name}:{record.get('unique_id', index)}", record[field]))
    else:
        for index, record in enumerate(_read_jsonl(data_dir / "benchmarks" / "mbpp-all.jsonl")):
            items.append((f"mbpp:{record['task_id']}", record["text"]))
        with gzip.open(data_dir / "benchmarks" / "HumanEval.jsonl.gz", "rt", encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    record = json.loads(line)
                    items.append((f"humaneval:{record['task_id']}", record["prompt"]))
    return items


def _benchmark_index(data_dir: Path, domain: str) -> SimilarityIndex:
    index = SimilarityIndex(LEAKAGE_THRESHOLD)
    for identifier, text in _load_benchmarks(data_dir, domain):
        index.add(identifier, text)
    return index


def _select_math(records: list[dict[str, Any]], benchmark: SimilarityIndex, limit: int, counts: Counter) -> list[dict[str, Any]]:
    selected: list[dict[str, Any]] = []
    accepted = SimilarityIndex(DEDUP_THRESHOLD)
    for record in records:
        leak = benchmark.match(record["prompt"])
        if leak:
            counts[f"benchmark_{leak[2]}_rejected"] += 1
            continue
        duplicate = accepted.match(record["prompt"])
        if duplicate:
            counts[f"train_{duplicate[2]}_duplicate_rejected"] += 1
            continue
        accepted.add(record["id"] if "id" in record else record["source"]["raw_id"], record["prompt"])
        selected.append(record)
        if len(selected) == limit:
            break
    counts["selected_before_split"] = len(selected)
    return selected


def _select_cases(io: dict[str, Any], seed: int, raw_id: str, maximum: int = 3) -> list[int]:
    indices = list(range(len(io["inputs"])))
    random.Random(_stable_key(seed, "code-tests", raw_id, 0)).shuffle(indices)
    return sorted(indices[:maximum])


def _code_candidate(raw: dict[str, Any], filename: str, row: int, seed: int) -> dict[str, Any] | None:
    question = raw["question"].strip()
    if raw["source"] == "hackerrank" or not (40 <= len(question) <= 16000):
        return None
    if "interactive" in question.lower() or any(token in question for token in ("<image>", "<img", "[asy]")):
        return None
    try:
        solutions = json.loads(raw["solutions"])
        io = json.loads(raw["input_output"])
    except (TypeError, ValueError, json.JSONDecodeError):
        return None
    if not isinstance(solutions, list) or not solutions or not isinstance(io, dict):
        return None
    inputs, outputs = io.get("inputs"), io.get("outputs")
    if not isinstance(inputs, list) or not isinstance(outputs, list) or not inputs or len(inputs) != len(outputs):
        return None
    raw_id = f"{filename}:{row}"
    if raw_id in {"taco-train-00000-of-00009.parquet:451", "taco-train-00000-of-00009.parquet:1069"}:
        return None
    case_indices = _select_cases(io, seed, raw_id)
    cases = [{"input": inputs[index], "output": outputs[index]} for index in case_indices]
    if any(len(str(case["input"])) > 8192 or len(str(case["output"])) > 8192 for case in cases):
        return None
    fn_name = io.get("fn_name")
    prompt = question
    if fn_name:
        prompt += f"\n\nImplement the function `{fn_name}`."
        if raw.get("starter_code"):
            prompt += f"\n\nStarter code:\n```python\n{raw['starter_code'].strip()}\n```"
    else:
        prompt += "\n\nRead the input from standard input and write the answer to standard output."
    compilable = []
    for index, code in enumerate(solutions):
        if not isinstance(code, str) or not (20 <= len(code) <= 20000) or "\x00" in code:
            continue
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", SyntaxWarning)
                compile(code, f"<{raw_id}:solution-{index}>", "exec")
        except (SyntaxError, ValueError):
            continue
        compilable.append((len(code), index, code.strip()))
    if not compilable:
        return None
    compilable.sort()
    source = dict(SOURCE_METADATA["code"])
    source.update({"file": filename, "row": row, "raw_id": raw_id, "upstream_source": raw["source"], "problem_url": raw.get("url"), "difficulty": raw.get("difficulty")})
    tests = {"kind": "function" if fn_name else "stdin", "fn_name": fn_name, "cases": cases}
    return {"domain": "code", "prompt": prompt, "source": source, "tests": tests, "solution_candidates": compilable[:6]}


def _code_candidates(data_dir: Path, seed: int) -> tuple[list[dict[str, Any]], Counter]:
    import pyarrow.parquet as pq

    counts: Counter = Counter()
    records = []
    for filename in ("taco-train-00000-of-00009.parquet", "taco-train-00001-of-00009.parquet", "taco-train-00002-of-00009.parquet"):
        parquet = pq.ParquetFile(data_dir / "raw" / filename)
        row = 0
        for batch in parquet.iter_batches(batch_size=256):
            for raw in batch.to_pylist():
                counts["raw_rows"] += 1
                record = _code_candidate(raw, filename, row, seed)
                if record is None:
                    counts["basic_filter_rejected"] += 1
                else:
                    counts["basic_eligible"] += 1
                    records.append(record)
                row += 1
    records.sort(key=lambda record: _stable_key(seed, "code", record["source"]["file"], record["source"]["row"]))
    counts["candidate_pool"] = len(records)
    return records, counts


def _normalize_program_output(value: str) -> str:
    return "\n".join(line.rstrip() for line in value.strip().splitlines())


def _run_stdin_case(code: str, case: dict[str, Any], timeout_seconds: float) -> Any:
    harness = f"""import subprocess as _subprocess
import sys as _sys
_process = _subprocess.run(
    [_sys.executable, '-B', '-c', {code!r}],
    input={str(case['input'])!r}, text=True,
    stdout=_subprocess.PIPE, stderr=_subprocess.PIPE,
    timeout={max(1.0, timeout_seconds - 1.0)!r},
)
assert _process.returncode == 0, (_process.returncode, _process.stderr[-2000:])
def _normalize_output(value):
    return '\\n'.join(line.rstrip() for line in value.strip().splitlines())
assert _normalize_output(_process.stdout) == _normalize_output({str(case['output'])!r}), (_process.stdout[-2000:], {str(case['output'])!r}[-2000:])
"""
    return run_python_tests(harness, "assert True", timeout_seconds=timeout_seconds, memory_mb=768, max_output_bytes=8192)


def _function_assertions(tests: dict[str, Any]) -> list[str]:
    name = tests["fn_name"]
    assertions = []
    for case in tests["cases"]:
        arguments = case["input"]
        call = f"{name}(*{arguments!r})" if isinstance(arguments, (list, tuple)) else f"{name}({arguments!r})"
        assertions.append(f"assert {call} == {case['output']!r}")
    return assertions


def _validate_code_candidate(candidate: dict[str, Any], timeout_seconds: float = 5.0) -> dict[str, Any] | None:
    for _, solution_index, code in candidate["solution_candidates"]:
        results = []
        if candidate["tests"]["kind"] == "function":
            response = f"```python\n{code}\n```"
            result = grade_python_answer(response, _function_assertions(candidate["tests"]), timeout_seconds=timeout_seconds, memory_mb=768, max_output_bytes=8192)
            results.append(result)
        else:
            for case in candidate["tests"]["cases"]:
                result = _run_stdin_case(code, case, timeout_seconds)
                results.append(result)
                if not result.passed:
                    break
        if all(result.passed for result in results):
            source = dict(candidate["source"])
            source["solution_index"] = solution_index
            return {
                "domain": "code",
                "prompt": candidate["prompt"],
                "response": f"```python\n{code}\n```",
                "tests": candidate["tests"],
                "source": source,
                "validation": {
                    "status": "passed",
                    "grader": "qwen3_mopd.code_sandbox.run_python_tests",
                    "test_cases_passed": len(results),
                    "execution_statuses": [result.status for result in results],
                    "network_isolation": False,
                    "security_boundary": False,
                },
            }
    return None


def _select_code(records: list[dict[str, Any]], benchmark: SimilarityIndex, limit: int, counts: Counter, workers: int) -> list[dict[str, Any]]:
    selected: list[dict[str, Any]] = []
    accepted = SimilarityIndex(DEDUP_THRESHOLD)
    attempted_exact: set[str] = set()
    pending: list[dict[str, Any]] = []
    for record in records:
        normalized = _normalize(record["prompt"])
        if normalized in attempted_exact:
            counts["train_exact_duplicate_rejected"] += 1
            continue
        attempted_exact.add(normalized)
        leak = benchmark.match(record["prompt"])
        if leak:
            counts[f"benchmark_{leak[2]}_rejected"] += 1
            continue
        duplicate = accepted.match(record["prompt"])
        if duplicate:
            counts[f"train_{duplicate[2]}_duplicate_rejected"] += 1
            continue
        pending.append(record)

    batch_size = max(8, workers * 2)
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as executor:
        for start in range(0, len(pending), batch_size):
            batch = pending[start:start + batch_size]
            results = list(executor.map(_validate_code_candidate, batch))
            counts["execution_candidates"] += len(batch)
            for candidate, result in zip(batch, results):
                if result is None:
                    counts["execution_failed_rejected"] += 1
                    continue
                duplicate = accepted.match(result["prompt"])
                if duplicate:
                    counts[f"train_{duplicate[2]}_duplicate_rejected"] += 1
                    continue
                accepted.add(result["source"]["raw_id"], result["prompt"])
                selected.append(result)
                if len(selected) == limit:
                    break
            if len(selected) == limit:
                break
    counts["selected_before_split"] = len(selected)
    return selected


def _assign_splits(domain: str, records: list[dict[str, Any]], train_count: int, validation_count: int) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    if len(records) != train_count + validation_count:
        raise RuntimeError(f"only {len(records)} verified {domain} records; requested {train_count + validation_count}")
    output = []
    for split, split_records in (("train", records[:train_count]), ("validation", records[train_count:])):
        renamed = []
        for index, original in enumerate(split_records):
            record = dict(original)
            record["id"] = f"{domain}-{split}-{index:06d}"
            renamed.append(record)
        output.append(renamed)
    return output[0], output[1]


def _file_metadata(data_dir: Path) -> list[dict[str, Any]]:
    result = []
    for item in FILES:
        path = data_dir / item["path"]
        result.append({"path": str(path), "url": item["url"], "bytes": path.stat().st_size, "sha256": _sha256(path), "expected_sha256": item["sha256"]})
    return result


def _provenance(data_dir: Path, seed: int, train_count: int, validation_count: int, math_counts: Counter, code_counts: Counter, outputs: list[Path]) -> dict[str, Any]:
    return {
        "schema_version": 1,
        "seed": seed,
        "targets": {"train_per_domain": train_count, "validation_per_domain": validation_count},
        "commands": {
            "download": f"{sys.executable} -m qwen3_mopd.data_prep download --data-dir {data_dir}",
            "prepare": f"{sys.executable} -m qwen3_mopd.data_prep prepare --data-dir {data_dir} --seed {seed} --train-per-domain {train_count} --validation-per-domain {validation_count}",
            "verify": f"{sys.executable} -m qwen3_mopd.data_prep verify --data-dir {data_dir} --seed {seed} --train-per-domain {train_count} --validation-per-domain {validation_count}",
        },
        "sources": SOURCE_METADATA,
        "benchmarks_for_exclusion_only": BENCHMARK_METADATA,
        "downloaded_files": _file_metadata(data_dir),
        "filters": {
            "math": {
                "allowed_upstream_sources": sorted(MATH_SOURCES),
                "excluded_upstream_sources": ["gsm8k", "math", "orca_math", "synthetic_amc", "synthetic_math"],
                "prompt_characters": [40, 6000],
                "response_characters": [40, 12000],
                "requires": "explicit final boxed scalar answer supported by the existing math grader; no diagrams, images, or URLs",
                "candidate_pool": "12000 smallest deterministic keyed hashes over all basic-eligible rows in the pinned first shard",
                "correctness_scope": "Checks the source solution's explicit final answer with the existing grader; this is parser/self-consistency validation, not an independent mathematical proof.",
            },
            "code": {
                "excluded_upstream_sources": ["hackerrank (dataset card states legal rights are unknown)"],
                "revalidation_excluded_raw_ids": [
                    "taco-train-00000-of-00009.parquet:451 (failed the full second validation run)",
                    "taco-train-00000-of-00009.parquet:1069 (hash-order-dependent wrong output on revalidation)",
                ],
                "stdin_hash_seed": "PYTHONHASHSEED=0 inherited from the scrubbed executor environment",
                "prompt_characters": [40, 16000],
                "solution_characters": [20, 20000],
                "requires": "Python-3-compilable reference solution and paired trusted tests; no interactive problems or image-dependent prompts",
                "tests_per_problem": "up to 3 deterministic seeded selections, all must pass",
                "solution_order": "up to 6 shortest Python-3-compilable reference solutions, original indices retained",
                "stdin_test_case_characters_max": 8192,
                "executor": "Existing restricted subprocess with timeout, memory/output/process limits and scrubbed environment; not a complete security sandbox; network isolation disabled.",
            },
        },
        "deduplication_and_leakage": {
            "normalization": "Unicode NFKC, lowercase, Unicode alphanumeric word tokens joined by spaces",
            "exact": "normalized prompt equality",
            "approximate": "word 5-gram MinHash (64 hashes, 16 bands of 4), then exact maximum of Jaccard and containment for LSH candidates",
            "train_validation_duplicate_threshold": DEDUP_THRESHOLD,
            "benchmark_leakage_threshold": LEAKAGE_THRESHOLD,
            "scope": "All GSM8K test, MATH-500, all 974 MBPP rows, and all 164 HumanEval rows; lexical checks do not guarantee detection of semantic paraphrases.",
        },
        "stage_counts": {"math": dict(math_counts), "code": dict(code_counts)},
        "outputs": [{"path": str(path), "bytes": path.stat().st_size, "sha256": _sha256(path), "rows": len(_read_jsonl(path))} for path in outputs],
    }


def _prepare(data_dir: Path, seed: int, train_count: int, validation_count: int, workers: int) -> None:
    missing = [str(data_dir / item["path"]) for item in FILES if not (data_dir / item["path"]).exists()]
    if missing:
        raise FileNotFoundError("missing pinned inputs: " + ", ".join(missing))
    for item in FILES:
        actual = _sha256(data_dir / item["path"])
        if actual != item["sha256"]:
            raise ValueError(f"SHA-256 mismatch for {data_dir / item['path']}: {actual}")
    limit = train_count + validation_count
    math_records, math_counts = _math_candidates(data_dir, seed, max(12000, limit * 4))
    math_selected = _select_math(math_records, _benchmark_index(data_dir, "math"), limit, math_counts)
    code_records, code_counts = _code_candidates(data_dir, seed)
    code_selected = _select_code(code_records, _benchmark_index(data_dir, "code"), limit, code_counts, workers)
    math_train, math_validation = _assign_splits("math", math_selected, train_count, validation_count)
    code_train, code_validation = _assign_splits("code", code_selected, train_count, validation_count)
    paths = {name: data_dir / name for name in ("math_train.jsonl", "math_validation.jsonl", "code_train.jsonl", "code_validation.jsonl", "sft_train.jsonl", "sft_validation.jsonl")}
    _write_jsonl(paths["math_train.jsonl"], math_train)
    _write_jsonl(paths["math_validation.jsonl"], math_validation)
    _write_jsonl(paths["code_train.jsonl"], code_train)
    _write_jsonl(paths["code_validation.jsonl"], code_validation)
    _write_jsonl(paths["sft_train.jsonl"], math_train + code_train)
    _write_jsonl(paths["sft_validation.jsonl"], math_validation + code_validation)
    provenance = _provenance(data_dir, seed, train_count, validation_count, math_counts, code_counts, list(paths.values()))
    _write_json(data_dir / "provenance.json", provenance)
    print(json.dumps({"math": dict(math_counts), "code": dict(code_counts)}, ensure_ascii=False, sort_keys=True))


def _audit_records(records: list[dict[str, Any]], benchmark: SimilarityIndex, counts: Counter) -> None:
    accepted = SimilarityIndex(DEDUP_THRESHOLD)
    identifiers: set[str] = set()
    for record in records:
        missing = REQUIRED_FIELDS - set(record)
        if missing:
            raise ValueError(f"{record.get('id')} missing fields {sorted(missing)}")
        if record["id"] in identifiers:
            raise ValueError(f"duplicate id {record['id']}")
        identifiers.add(record["id"])
        leak = benchmark.match(record["prompt"])
        if leak:
            counts[f"benchmark_{leak[2]}_remaining"] += 1
        duplicate = accepted.match(record["prompt"])
        if duplicate:
            counts[f"train_{duplicate[2]}_duplicate_remaining"] += 1
        accepted.add(record["id"], record["prompt"])


def _verify(data_dir: Path, seed: int, train_count: int, validation_count: int, workers: int) -> None:
    expected = {"train": train_count, "validation": validation_count}
    all_records = []
    counts_by_domain = {}
    for domain in ("math", "code"):
        benchmark = _benchmark_index(data_dir, domain)
        for split in ("train", "validation"):
            records = _read_jsonl(data_dir / f"{domain}_{split}.jsonl")
            if len(records) != expected[split] or any(record["domain"] != domain for record in records):
                raise ValueError(f"invalid {domain} {split} count or domain")
            counts: Counter = Counter()
            _audit_records(records, benchmark, counts)
            counts_by_domain[f"{domain}_{split}"] = dict(counts)
            all_records.extend(records)
    for split in ("train", "validation"):
        combined = _read_jsonl(data_dir / f"sft_{split}.jsonl")
        separate = [record for record in all_records if record["id"].endswith(f"-{split}-{record['id'].rsplit('-', 1)[-1]}") and f"-{split}-" in record["id"]]
        if combined != separate:
            raise ValueError(f"sft_{split}.jsonl does not equal domain files")
    train = [record for record in all_records if "-train-" in record["id"]]
    validation = [record for record in all_records if "-validation-" in record["id"]]
    cross_index = SimilarityIndex(DEDUP_THRESHOLD)
    for record in train:
        cross_index.add(record["id"], record["prompt"])
    cross_matches = []
    for record in validation:
        match = cross_index.match(record["prompt"])
        if match:
            cross_matches.append({"validation_id": record["id"], "train_id": match[0], "score": match[1], "kind": match[2]})
    math_failures = []
    for record in (item for item in all_records if item["domain"] == "math"):
        try:
            grade = grade_math_answer(record["answer"], record["response"])
        except Exception as error:
            math_failures.append({"id": record["id"], "error": str(error)})
        else:
            if not grade.correct:
                math_failures.append({"id": record["id"], "method": grade.method, "extracted": grade.extracted})
    code_failures = []
    code_records = [item for item in all_records if item["domain"] == "code"]

    def validate_saved(record: dict[str, Any]) -> tuple[str, bool]:
        code = record["response"].removeprefix("```python\n").removesuffix("\n```")
        if record["tests"]["kind"] == "function":
            result = grade_python_answer(record["response"], _function_assertions(record["tests"]), timeout_seconds=5.0, memory_mb=768, max_output_bytes=8192)
            return record["id"], result.passed
        for case in record["tests"]["cases"]:
            if not _run_stdin_case(code, case, 5.0).passed:
                return record["id"], False
        return record["id"], True

    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as executor:
        for identifier, passed in executor.map(validate_saved, code_records):
            if not passed:
                code_failures.append(identifier)
    output_failures = {key: value for key, value in counts_by_domain.items() if value}
    result = {
        "status": "passed" if not (output_failures or cross_matches or math_failures or code_failures) else "failed",
        "seed": seed,
        "expected_counts": expected,
        "actual_counts": {"math_train": train_count, "math_validation": validation_count, "code_train": train_count, "code_validation": validation_count, "total": len(all_records)},
        "dedup_and_leakage_remaining": counts_by_domain,
        "train_validation_approximate_matches": cross_matches,
        "math_revalidation": {"checked": train_count + validation_count, "failed": math_failures},
        "code_revalidation": {"checked": len(code_records), "failed": code_failures, "executor": "restricted subprocess, not a complete security sandbox"},
        "leakage_scope": "Lexical exact/approximate checks only; semantic paraphrase detection is not guaranteed.",
    }
    _write_json(data_dir / "verification.json", result)
    print(json.dumps(result, ensure_ascii=False, sort_keys=True))
    if result["status"] != "passed":
        raise RuntimeError("verification failed; see verification.json")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Prepare traceable, validated Math/Code SFT data")
    subparsers = parser.add_subparsers(dest="command", required=True)
    for command in ("download", "prepare", "verify"):
        sub = subparsers.add_parser(command)
        sub.add_argument("--data-dir", type=Path, default=Path("data"))
        if command != "download":
            sub.add_argument("--seed", type=int, default=SEED)
            sub.add_argument("--train-per-domain", type=int, default=2000)
            sub.add_argument("--validation-per-domain", type=int, default=100)
            sub.add_argument("--workers", type=int, default=8)
    args = parser.parse_args(argv)
    if args.command == "download":
        _download(args.data_dir)
        return 0
    if args.train_per_domain < 1 or args.validation_per_domain < 1 or args.workers < 1:
        parser.error("counts and workers must be positive")
    if args.command == "prepare":
        _prepare(args.data_dir, args.seed, args.train_per_domain, args.validation_per_domain, args.workers)
    else:
        _verify(args.data_dir, args.seed, args.train_per_domain, args.validation_per_domain, args.workers)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
