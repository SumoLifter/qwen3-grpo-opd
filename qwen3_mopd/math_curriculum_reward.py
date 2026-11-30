"""Versioned exact-answer contracts for the expanded math curriculum.

Plain references preserve the previous rational reward. Typed references admit
real scalars, explicitly identified coordinates, and angles measured in degrees.
The envelope is dataset metadata; it is never shown to the generating model.
"""
from __future__ import annotations

from functools import lru_cache
import json
import re

from qwen3_mopd.math_rational_reward import compute_score as rational_score, final_surface
from qwen3_mopd.math_symbolic_reward import parse_answer

PREFIX = "MOPD_TYPED_V1:"
_COORDINATES = re.compile(r"(?i)\b(?:coordinates?|ordered (?:pair|triple)|position vector|point[s]?)\b")
_INTERVAL = re.compile(r"(?i)\b(?:intervals?|solution sets?|range|domain)\b")
_DEGREES = re.compile(r"(?i)\bdegrees?\b|\\circ|°")


def _real(value):
    return value is not None and not value.free_symbols and value.is_real is True and value.is_finite is True


def make_contract(answer: str, prompt: str) -> str | None:
    """Admit only the selected answer kinds with question-level disambiguation."""
    value = parse_answer(answer)
    if value is None:
        return None
    kind = value[0]
    bare_degrees = False
    if kind == 'scalar':
        if not _real(value[1]):
            return None
    elif kind == 'degrees':
        if not _real(value[1]):
            return None
        bare_degrees = bool(_DEGREES.search(prompt))
    elif kind == 'ordered':
        if not _COORDINATES.search(prompt) or _INTERVAL.search(prompt):
            return None
        if not 2 <= len(value[1]) <= 3 or not all(_real(x) for x in value[1]):
            return None
    else:
        return None
    return PREFIX + json.dumps({'kind': kind, 'answer': answer, 'allow_bare_degrees': bare_degrees}, sort_keys=True, ensure_ascii=False)


@lru_cache(maxsize=32768)
def _reference(reference):
    if not isinstance(reference, str) or not reference.startswith(PREFIX):
        return None
    item = json.loads(reference[len(PREFIX):])
    value = parse_answer(item['answer'])
    if value is None or value[0] != item['kind'] or item['kind'] not in {'scalar', 'degrees', 'ordered'}:
        raise ValueError('invalid typed reference contract')
    scalars = value[1] if value[0] == 'ordered' else [value[1]]
    if not all(_real(x) for x in scalars):
        raise ValueError('typed reference must contain bounded real constants')
    return item, value


def _equal(a, b):
    if a == b:
        return True
    import sympy
    return sympy.simplify(a - b) == 0


def compute_score(data_source, solution_str, ground_truth, extra_info=None, **kwargs):
    if data_source != 'qwen3_mopd/math':
        raise ValueError(f'unsupported reward data source: {data_source}')
    if not isinstance(ground_truth, str) or not ground_truth.startswith(PREFIX):
        return rational_score(data_source, solution_str, ground_truth, extra_info, **kwargs)
    item, expected = _reference(ground_truth)
    surface = final_surface(solution_str)
    actual = parse_answer(surface)
    correct = False
    if actual is not None:
        if expected[0] == 'degrees' and item['allow_bare_degrees'] and actual[0] == 'scalar':
            actual = ('degrees', actual[1])
        if expected[0] == actual[0]:
            if expected[0] == 'ordered':
                correct = len(expected[1]) == len(actual[1]) and all(_real(y) and _equal(x, y) for x, y in zip(expected[1], actual[1]))
            elif _real(actual[1]):
                correct = _equal(expected[1], actual[1])
    return {'score': float(correct), 'correct': float(correct), 'answer_extracted': float(surface is not None), 'typed_reference': 1.0}
