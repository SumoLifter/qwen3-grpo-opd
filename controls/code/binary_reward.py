"""Binary code reward with early exit for failed independent stdin tests."""
from functools import lru_cache
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import json

from qwen3_mopd import grpo_reward

SANDBOX = Path(__file__).with_name("score_rollouts.py")

@lru_cache(maxsize=1)
def install_sandbox():
    spec = spec_from_file_location("frozen_code_sandbox", SANDBOX)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"could not load sandbox: {SANDBOX}")
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    module.install_isolated_runner()

def compute_score(data_source, solution_str, ground_truth, extra_info=None,
                  code_timeout_seconds=5.0, code_reward_mode="binary"):
    if code_reward_mode != "binary":
        raise ValueError("this run requires binary code rewards")
    install_sandbox()
    tests = json.loads(ground_truth) if isinstance(ground_truth, str) else ground_truth
    if tests["kind"] != "stdin":
        result = grpo_reward.compute_score(data_source, solution_str, tests, extra_info,
                                           code_timeout_seconds=code_timeout_seconds, code_reward_mode="binary")
        return {key: result[key] for key in ("score", "correct", "execution_timeout", "execution_error")} | {
            "stdin_cases_checked": 0
        }

    cases = tests["cases"]
    if not cases:
        raise ValueError("code reward requires at least one test case")
    code = grpo_reward.extract_python_code(solution_str)
    for checked, case in enumerate(cases, 1):
        result = grpo_reward._run_stdin_case(code, case, code_timeout_seconds)
        if not result.passed:
            return {"score": 0.0, "correct": 0.0, "execution_timeout": float(result.status == "timeout"),
                    "execution_error": float(result.status == "error"), "stdin_cases_checked": checked}
    return {"score": 1.0, "correct": 1.0, "execution_timeout": 0.0, "execution_error": 0.0,
            "stdin_cases_checked": len(cases)}

if __name__ == "__main__":
    stdin = {"kind": "stdin", "cases": [{"input": "2\n", "output": "3"}, {"input": "5\n", "output": "6"}]}
    function = {"kind": "function", "fn_name": "increment", "cases": [{"input": [1], "output": 2}]}
    assertions = {"kind": "assertions", "cases": ["assert increment(1) == 2"]}
    cases = [
        (stdin, "print(int(input()) + 1)", 1, 2),
        (stdin, "print(0)", 0, 1),
        (stdin, "print(3)", 0, 2),
        (function, "def increment(x):\n    return x + 1", 1, 0),
        (assertions, "def increment(x):\n    return x + 1", 1, 0),
    ]
    for tests, code, expected, checked in cases:
        fast = compute_score("qwen3_mopd/code", code, tests)
        original = grpo_reward.compute_score("qwen3_mopd/code", code, tests)
        assert fast["score"] == fast["correct"] == original["score"] == expected, fast
        assert fast["stdin_cases_checked"] == checked
    print("isolated reward and binary parity verified for stdin, function, assertions", flush=True)
