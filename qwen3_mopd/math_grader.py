from __future__ import annotations

import math
import multiprocessing
import re
from dataclasses import dataclass
from fractions import Fraction
from typing import Any


@dataclass(frozen=True)
class MathGrade:
    correct: bool
    extracted: str | None
    method: str


_ANSWER_RE = re.compile(r"<answer>\s*(.*?)\s*</answer>", re.IGNORECASE | re.DOTALL)
_BOXED_RE = re.compile(r"\\boxed\s*\{")
_FINAL_RE = re.compile(
    r"(?:final answer|answer|答案|最终答案)\s*(?:is|为|是)?\s*[:：]?\s*([^\n]+)",
    re.IGNORECASE,
)
_NUMBER_RE = re.compile(
    r"(?<![\w.])[-+]?(?:(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d*)?|\.\d+)"
    r"(?:[eE][-+]?\d+)?(?![\w.])"
)


def extract_math_answer(response: str) -> str | None:
    matches = _ANSWER_RE.findall(response)
    if matches:
        return matches[-1].strip()

    boxed = _extract_last_boxed(response)
    if boxed is not None:
        return boxed.strip()

    matches = _FINAL_RE.findall(response)
    if matches:
        return matches[-1].strip().rstrip(" .。;；")

    matches = _NUMBER_RE.findall(response)
    if matches:
        return matches[-1].strip()
    return None


def grade_math_answer(
    reference: str,
    response: str,
    *,
    rel_tol: float = 1e-6,
    abs_tol: float = 1e-8,
    symbolic: bool = True,
    prompt: str | None = None,
) -> MathGrade:
    predicted = extract_math_answer(response)
    if predicted is None:
        return MathGrade(False, None, "no_answer")

    if _ANSWER_RE.search(reference) or _BOXED_RE.search(reference) or _FINAL_RE.search(reference):
        expected = extract_math_answer(reference) or reference.strip()
    else:
        expected = reference.strip()
    left = _normalize(expected)
    right = _normalize(predicted)
    if not left or not right:
        return MathGrade(False, predicted, "empty_answer")
    if left == right:
        return MathGrade(True, predicted, "exact")
    if _tuple_equal(left, right, rel_tol, abs_tol, symbolic):
        return MathGrade(True, predicted, "tuple")

    expected_number = _parse_number(left)
    predicted_number = _parse_number(right)
    if expected_number is not None and predicted_number is not None:
        if expected_number == predicted_number:
            return MathGrade(True, predicted, "numeric_exact")
        if _is_close(expected_number, predicted_number, rel_tol, abs_tol):
            return MathGrade(True, predicted, "numeric_close")
        if _rounded_decimal_equal(expected, predicted):
            return MathGrade(True, predicted, "rounded_decimal")
        return MathGrade(False, predicted, "numeric_mismatch")

    if prompt and re.fullmatch(r"[A-E]", left) and not re.fullmatch(r"[A-E]", right):
        choice = _mcq_option(prompt, left)
        if choice and grade_math_answer(choice, f"\\boxed{{{right}}}", rel_tol=rel_tol, abs_tol=abs_tol, symbolic=symbolic).correct:
            return MathGrade(True, predicted, "mcq_option_value")
    if symbolic and _symbolic_equal(left, right):
        return MathGrade(True, predicted, "symbolic")
    return MathGrade(False, predicted, "mismatch")


def _tuple_equal(expected: str, actual: str, rel_tol: float, abs_tol: float, symbolic: bool) -> bool:
    expected_parts = _tuple_parts(expected)
    actual_parts = _tuple_parts(actual)
    if expected_parts is None or actual_parts is None or len(expected_parts) != len(actual_parts):
        return False
    for expected_part, actual_part in zip(expected_parts, actual_parts):
        expected_part = _normalize(expected_part)
        actual_part = _normalize(actual_part)
        if expected_part == actual_part:
            continue
        expected_number = _parse_number(expected_part)
        actual_number = _parse_number(actual_part)
        if expected_number is not None and actual_number is not None:
            if expected_number == actual_number or _is_close(
                expected_number, actual_number, rel_tol, abs_tol
            ):
                continue
            return False
        if not symbolic or not _symbolic_equal(expected_part, actual_part):
            return False
    return True


def _tuple_parts(value: str) -> list[str] | None:
    value = value.strip()
    if not value.startswith("(") or not value.endswith(")"):
        return None
    depth = 0
    parts = []
    start = 1
    for index, character in enumerate(value):
        if character in "([{":
            depth += 1
        elif character in ")]}":
            depth -= 1
            if depth == 0 and index != len(value) - 1:
                return None
        elif character == "," and depth == 1:
            parts.append(value[start:index])
            start = index + 1
    if depth != 0:
        return None
    parts.append(value[start:-1])
    if any(not part.strip() for part in parts):
        return None
    return parts


def _extract_last_boxed(text: str) -> str | None:
    starts = list(_BOXED_RE.finditer(text))
    for match in reversed(starts):
        start = match.end()
        depth = 1
        for index in range(start, len(text)):
            if text[index] == "{":
                depth += 1
            elif text[index] == "}":
                depth -= 1
                if depth == 0:
                    return text[start:index]
    return None


def _normalize(value: str) -> str:
    value = value.strip()
    value = value.replace("$", "")
    value = re.sub(r"^[A-Za-z](?:_\w+)?\s*=\s*", "", value)
    value = value.replace("\\left", "").replace("\\right", "")
    value = value.replace("\\!", "").replace("\\,", "").replace("\\ ", " ")
    value = value.replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac")
    value = value.replace("\\cdot", "*").replace("\\times", "*")
    value = value.replace("−", "-").replace("×", "*").replace("÷", "/")
    value = re.sub(r"^\s*(-?)\s*(\d+)\s*\\frac\s*\{([^{}]+)\}\s*\{([^{}]+)\}", lambda match: f"{match.group(1)}({match.group(2)}+{match.group(3)}/{match.group(4)})", value)
    value = re.sub(r"\s*\^\s*\\?(?:circ|degree)\s*", "", value, flags=re.IGNORECASE)
    value = re.sub(r"(?<=\d),(?=\d{3}(?:\D|$))", "", value)
    value = re.sub(r"\\text\s*\{([^{}]*)\}", r"\1", value)
    return value.strip().rstrip(" .。;；")


def _rounded_decimal_equal(expected: str, actual: str) -> bool:
    expected_match = re.fullmatch(r"[-+]?\d+\.(\d+)", expected.replace(" ", ""))
    actual_match = re.fullmatch(r"[-+]?\d+\.(\d+)", actual.replace(" ", ""))
    if not expected_match or not actual_match:
        return False
    expected_places = len(expected_match.group(1))
    actual_places = len(actual_match.group(1))
    if expected_places < 4 or not 1 <= actual_places < expected_places:
        return False
    try:
        return round(float(expected), actual_places) == float(actual)
    except ValueError:
        return False


def _mcq_option(prompt: str, letter: str) -> str | None:
    matches = list(re.finditer(r"\(([A-E])\)\s*", prompt))
    for index, match in enumerate(matches):
        if match.group(1) != letter:
            continue
        end = matches[index + 1].start() if index + 1 < len(matches) else len(prompt)
        return prompt[match.end():end].strip()
    return None


def _parse_number(value: str) -> Fraction | None:
    value = value.replace(" ", "")
    if not re.fullmatch(r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?", value):
        return None
    try:
        return Fraction(value)
    except (ValueError, ZeroDivisionError):
        return None


def _is_close(expected: Fraction, actual: Fraction, rel_tol: float, abs_tol: float) -> bool:
    try:
        expected_float = float(expected)
        actual_float = float(actual)
    except OverflowError:
        return False
    if not math.isfinite(expected_float) or not math.isfinite(actual_float):
        return False
    return math.isclose(actual_float, expected_float, rel_tol=rel_tol, abs_tol=abs_tol)


_SYMBOLIC_TIMEOUT_SECONDS = 5.0


def _symbolic_equal(expected: str, actual: str) -> bool:
    if len(expected) > 512 or len(actual) > 512:
        return False
    if any(token in expected + actual for token in (";", "\n", "__", "lambda", "import")):
        return False
    context = multiprocessing.get_context("spawn")
    queue = context.Queue()
    process = context.Process(target=_symbolic_equal_worker, args=(expected, actual, queue), daemon=True)
    try:
        process.start()
        return bool(queue.get(timeout=_SYMBOLIC_TIMEOUT_SECONDS))
    except (OSError, RuntimeError, multiprocessing.TimeoutError):
        return False
    except Exception:
        return False
    finally:
        if process.pid is not None:
            if process.is_alive():
                process.terminate()
            process.join(timeout=1.0)
        queue.close()


def _symbolic_equal_worker(expected: str, actual: str, queue: Any) -> None:
    try:
        queue.put(_symbolic_equal_impl(expected, actual))
    except Exception:
        queue.put(False)


def _symbolic_equal_impl(expected: str, actual: str) -> bool:
    try:
        import sympy
        from sympy.parsing.sympy_parser import (
            convert_xor,
            implicit_multiplication_application,
            parse_expr,
            standard_transformations,
        )

        names = ("x", "y", "z", "a", "b", "c", "n", "pi", "E", "oo", "I")
        local_dict: dict[str, Any] = {
            name: getattr(sympy, name, sympy.Symbol(name)) for name in names
        }
        global_dict = {"__builtins__": {}}
        for name in (
            "Symbol",
            "Integer",
            "Float",
            "Rational",
            "Add",
            "Mul",
            "Pow",
            "sqrt",
            "exp",
            "log",
            "sin",
            "cos",
            "tan",
            "pi",
            "E",
            "oo",
            "I",
        ):
            global_dict[name] = getattr(sympy, name)
        transformations = standard_transformations + (
            implicit_multiplication_application,
            convert_xor,
        )
        expected_expr = parse_expr(
            _latex_to_sympy(expected),
            local_dict=local_dict,
            global_dict=global_dict,
            transformations=transformations,
            evaluate=False,
        )
        actual_expr = parse_expr(
            _latex_to_sympy(actual),
            local_dict=local_dict,
            global_dict=global_dict,
            transformations=transformations,
            evaluate=False,
        )
        difference = sympy.simplify(sympy.nsimplify(expected_expr, rational=True) - sympy.nsimplify(actual_expr, rational=True))
        return difference == 0
    except Exception:
        return False


def _latex_to_sympy(value: str) -> str:
    value = value.replace("\\pi", "pi").replace("\\infty", "oo")
    value = _replace_latex_command(value, "frac", 2)
    value = _replace_latex_command(value, "sqrt", 1)
    value = value.replace("{", "(").replace("}", ")")
    return value


def _replace_latex_command(value: str, command: str, argument_count: int) -> str:
    marker = "\\" + command
    while marker in value:
        start = value.find(marker)
        cursor = start + len(marker)
        arguments: list[str] = []
        for _ in range(argument_count):
            while cursor < len(value) and value[cursor].isspace():
                cursor += 1
            argument, cursor = _read_group(value, cursor)
            if argument is None:
                return value
            arguments.append(argument)
        if command == "frac":
            replacement = f"(({arguments[0]})/({arguments[1]}))"
        else:
            replacement = f"sqrt({arguments[0]})"
        value = value[:start] + replacement + value[cursor:]
    return value


def _read_group(value: str, cursor: int) -> tuple[str | None, int]:
    if cursor >= len(value):
        return None, cursor
    if value[cursor] != "{":
        return value[cursor], cursor + 1
    depth = 1
    start = cursor + 1
    cursor = start
    while cursor < len(value) and depth:
        if value[cursor] == "{":
            depth += 1
        elif value[cursor] == "}":
            depth -= 1
        cursor += 1
    if depth:
        return None, cursor
    return value[start : cursor - 1], cursor
