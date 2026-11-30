"""The same binary math scorer and punctuation normalization used for screening."""
import re

from qwen3_mopd.math_curriculum_reward_v2 import compute_score as math_score

TERMINAL_PUNCTUATION = re.compile(r"(?<=\})[.。]\s*(?=(?:\\\]|\\\)|\$\$|\$)\s*$)")


def compute_score(data_source, solution_str, ground_truth, extra_info=None, **kwargs):
    return math_score(
        data_source=data_source,
        solution_str=TERMINAL_PUNCTUATION.sub("", solution_str),
        ground_truth=ground_truth,
        extra_info=extra_info,
    )
