from __future__ import annotations

import re
from collections.abc import Sequence

from .code_sandbox import ExecutionResult, run_python_tests


_CODE_BLOCK_RE = re.compile(r"```(?:python|py)?\s*\n?(.*?)```", re.IGNORECASE | re.DOTALL)
_THINK_RE = re.compile(r"<think>.*?</think>", re.IGNORECASE | re.DOTALL)


def extract_python_code(response: str) -> str:
    blocks = _CODE_BLOCK_RE.findall(response)
    if blocks:
        return blocks[-1].strip()
    return _THINK_RE.sub("", response).strip()


def grade_python_answer(
    response: str,
    tests: str | Sequence[str],
    **execution_options,
) -> ExecutionResult:
    return run_python_tests(extract_python_code(response), tests, **execution_options)
