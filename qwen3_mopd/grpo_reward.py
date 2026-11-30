from __future__ import annotations

import json
import math
from typing import Any

from qwen3_mopd.code_grader import extract_python_code, grade_python_answer
from qwen3_mopd.code_sandbox import run_python_tests
from qwen3_mopd.math_grader import grade_math_answer


def _literal(value: Any) -> str:
    if isinstance(value, float):
        if math.isinf(value):
            return f"float({str(value)!r})"
        if math.isnan(value):
            return "float('nan')"
    if isinstance(value, list):
        return "[" + ", ".join(_literal(item) for item in value) + "]"
    if isinstance(value, tuple):
        return "(" + ", ".join(_literal(item) for item in value) + ("," if len(value) == 1 else "") + ")"
    if isinstance(value, dict):
        return "{" + ", ".join(f"{_literal(key)}: {_literal(item)}" for key, item in value.items()) + "}"
    return repr(value)


def _function_assertions(tests: dict[str, Any]) -> list[str]:
    name = tests["fn_name"]
    assertions = [
        "def _normalize_sequence(value):",
        "    if isinstance(value, (list, tuple)):",
        "        return [_normalize_sequence(item) for item in value]",
        "    return value",
    ]
    for case in tests["cases"]:
        arguments = case["input"] if "input" in case else case["args"]
        expected = case["output"] if "output" in case else case["expected"]
        call = f"{name}(*{_literal(arguments)})" if isinstance(arguments, (list, tuple)) else f"{name}({_literal(arguments)})"
        assertions.append(f"assert _normalize_sequence({call}) == _normalize_sequence({_literal(expected)})")
    return assertions


def _run_stdin_case(code: str, case: dict[str, Any], timeout_seconds: float):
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
    return run_python_tests(
        harness,
        "assert True",
        timeout_seconds=timeout_seconds,
        memory_mb=768,
        max_output_bytes=8192,
    )


def _grade_code(solution_str: str, tests: dict[str, Any], timeout_seconds: float) -> dict[str, float]:
    code = extract_python_code(solution_str)
    cases = tests["cases"]
    if not cases:
        raise ValueError("code reward requires at least one test case")
    if tests["kind"] == "stdin":
        results = [_run_stdin_case(code, case, timeout_seconds) for case in cases]
    elif tests["kind"] == "function":
        results = [
            run_python_tests(
                code,
                _function_assertions(tests),
                timeout_seconds=timeout_seconds,
                memory_mb=768,
                max_output_bytes=8192,
            )
        ]
    elif tests["kind"] == "assertions":
        results = [
            grade_python_answer(
                solution_str,
                cases,
                timeout_seconds=timeout_seconds,
                memory_mb=768,
                max_output_bytes=8192,
            )
        ]
    else:
        raise ValueError(f"unsupported code test kind: {tests['kind']!r}")
    passed = sum(result.passed for result in results)
    pass_rate = passed / len(results)
    return {
        "score": float(passed == len(results)),
        "correct": float(passed == len(results)),
        "test_case_pass_rate": pass_rate,
        "execution_timeout": float(any(result.status == "timeout" for result in results)),
        "execution_error": float(any(result.status == "error" for result in results)),
    }


def compute_score(
    data_source: str,
    solution_str: str,
    ground_truth: Any,
    extra_info: dict[str, Any] | None = None,
    code_timeout_seconds: float = 5.0,
    code_reward_mode: str = "binary",
) -> dict[str, float]:
    domain = (extra_info or {}).get("domain") or data_source.rsplit("/", 1)[-1]
    if domain == "math":
        grade = grade_math_answer(str(ground_truth), solution_str, prompt=(extra_info or {}).get("prompt"))
        return {
            "score": float(grade.correct),
            "correct": float(grade.correct),
            "answer_extracted": float(grade.extracted is not None),
        }
    if domain == "code":
        if isinstance(ground_truth, str):
            ground_truth = json.loads(ground_truth)
        if not isinstance(ground_truth, dict):
            raise TypeError("code ground_truth must be a test-suite object or JSON string")
        if code_reward_mode not in {"binary", "pass_rate"}:
            raise ValueError(f"unsupported code reward mode: {code_reward_mode!r}")
        grade = _grade_code(solution_str, ground_truth, code_timeout_seconds)
        if code_reward_mode == "pass_rate":
            grade["score"] = grade["test_case_pass_rate"]
        return grade
    raise ValueError(f"unsupported GRPO domain: {domain!r}")
