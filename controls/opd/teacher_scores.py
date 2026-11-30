import math

TOP_K = 20


def teacher_position(logprobs, token_id):
    if not logprobs or token_id not in logprobs or len(logprobs) not in (TOP_K, TOP_K + 1):
        raise ValueError("teacher did not return top-k and the actual token")
    actual = logprobs[token_id]
    extra_actual = len(logprobs) == TOP_K + 1
    # vLLM adds the actual token to the top-k dictionary. Its independent rank
    # can fall within k when its logprob ties with the cutoff.
    candidates = ((idx, item) for idx, item in logprobs.items() if not (extra_actual and idx == token_id))
    top = sorted(candidates, key=lambda entry: entry[1].rank)
    if (
        [item.rank for _, item in top] != list(range(1, TOP_K + 1))
        or not math.isfinite(actual.logprob)
        or not all(math.isfinite(item.logprob) for _, item in top)
    ):
        raise ValueError("teacher top-k ranks or logprobs are invalid")
    return {
        "token_id": token_id,
        "logprob": actual.logprob,
        "actual_token_rank": actual.rank,
        "extra_actual_token_entry": extra_actual,
        "top_token_ids": [idx for idx, _ in top],
        "top_logprobs": [item.logprob for _, item in top],
    }
