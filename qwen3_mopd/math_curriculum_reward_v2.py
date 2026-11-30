"""Curriculum reward v2: accept bare coordinate lists only in coordinate contracts."""
from __future__ import annotations

from qwen3_mopd.math_curriculum_reward import PREFIX, _equal, _real, _reference, make_contract
from qwen3_mopd.math_curriculum_reward import compute_score as version1_score
from qwen3_mopd.math_rational_reward import final_surface
from qwen3_mopd.math_symbolic_reward import parse_answer


def compute_score(data_source, solution_str, ground_truth, extra_info=None, **kwargs):
    result = version1_score(data_source, solution_str, ground_truth, extra_info, **kwargs)
    if result['correct'] or not isinstance(ground_truth, str) or not ground_truth.startswith(PREFIX):
        return result
    _, expected = _reference(ground_truth)
    surface = final_surface(solution_str)
    if expected[0] != 'ordered' or not surface or ',' not in surface:
        return result
    # The question-level contract has already excluded intervals and established
    # positional meaning. Do not reinterpret sets, ranges or scalar questions.
    if surface.startswith(('(', '[', r'\{')) or surface.endswith((')', ']', r'\}')):
        return result
    actual = parse_answer('(' + surface.strip() + ')')
    if actual is not None and actual[0] == 'ordered' and len(actual[1]) == len(expected[1]):
        correct = all(_real(y) and _equal(x, y) for x, y in zip(expected[1], actual[1]))
        if correct:
            result.update(score=1.0, correct=1.0, coordinate_surface_recovered=1.0)
    return result
