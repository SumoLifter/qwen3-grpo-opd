"""Align optional math diagnostic flags without changing the frozen grader."""
from functools import wraps


def align_reward_metadata(manager):
    original = manager.compute_score

    @wraps(original)
    def score_with_metadata(*args, **kwargs):
        result = dict(original(*args, **kwargs))
        result.setdefault('typed_reference', 0.0)
        result.setdefault('coordinate_surface_recovered', 0.0)
        return result

    manager.compute_score = score_with_metadata
    return manager
