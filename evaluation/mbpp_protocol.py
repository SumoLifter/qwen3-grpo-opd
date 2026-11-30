"""Use the tested MBPP entry point and its fixture for this evaluation."""
import ast
import re
from dataclasses import replace

from qwen3_mopd.benchmarks import load_benchmark as original_load_benchmark


def load_benchmark(name, path):
    problems = original_load_benchmark(name, path)
    if name != "mbpp":
        return problems

    corrected = []
    for problem in problems:
        signatures = {
            match[1]: match[0].rstrip()
            for match in re.finditer(r"^def\s+(\w+)\s*\([^\n]*", problem.source["code"], re.MULTILINE)
        }
        targets = {
            node.func.id
            for test in problem.tests
            for node in ast.walk(ast.parse(test))
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id in signatures
        }
        if len(targets) != 1:
            raise ValueError(f"MBPP {problem.id} has ambiguous tested functions: {sorted(targets)}")
        target = next(iter(targets))
        _, separator, previous = problem.prompt.rpartition("\n\nImplement this function signature:\n")
        if not separator or previous != next(iter(signatures.values())):
            raise ValueError(f"MBPP {problem.id} has an unexpected prompt format")
        prompt = problem.prompt.removesuffix(previous) + signatures[target]
        setup = problem.source.get("test_setup_code")
        tests = [setup, *problem.tests] if isinstance(setup, str) and setup.strip() else problem.tests
        corrected.append(replace(problem, prompt=prompt, tests=tests))
    return corrected
