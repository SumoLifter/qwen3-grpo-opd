"""Staged binary-reward rollouts with fixed-width optimizer groups."""
import numpy as np
import torch

from verl import DataProto
from verl.protocol import pad_dataproto_to_divisor, unpad_dataproto
from verl.trainer.ppo.reward import compute_reward

DRAWS = 4
SLOTS = 2 * DRAWS
STAGE_SEED_STRIDE = 512


def adaptive_generation(worker, prompts, metadata, reward_fn, seed):
    timings = {}
    padding_tokens = 0
    padding_responses = 0

    def generate(request, stage_seed):
        nonlocal padding_tokens, padding_responses
        request.meta_info = {**request.meta_info, "adaptive_sampling_seed": stage_seed}
        padded, padding = pad_dataproto_to_divisor(request, worker.world_size)
        padded.non_tensor_batch["fixed8_padding_row"] = np.arange(len(padded)) >= len(request)
        result = worker.generate_sequences(padded)
        if len(result) != len(padded) * DRAWS:
            raise RuntimeError("Adaptive rollout did not return four responses per prompt")
        for key, value in result.meta_info.pop("timing", {}).items():
            timings[key] = timings.get(key, 0) + value
        if padding:
            padding_responses += padding * DRAWS
            padding_tokens += int(result.non_tensor_batch["generated_tokens"][-padding * DRAWS:].sum())
        if padding_tokens > padding_responses:
            raise ValueError("A parallel padding response exceeded its single-token budget")
        return unpad_dataproto(result, padding * DRAWS)

    first = generate(prompts.select_idxs(np.arange(len(prompts))), seed)
    first_batch = metadata.repeat(repeat_times=DRAWS, interleave=True).union(first)
    rewards, _ = compute_reward(first_batch, reward_fn)
    scores = rewards.sum(-1).reshape(-1, DRAWS)
    if not bool(((scores == 0) | (scores == 1)).all()):
        raise ValueError("Adaptive rollout requires binary rewards")
    uniform = torch.where(scores.min(1).values == scores.max(1).values)[0].cpu().tolist()
    uniform_positions = {prompt: index for index, prompt in enumerate(uniform)}
    if uniform:
        extra = generate(prompts.select_idxs(np.array(uniform)), seed + STAGE_SEED_STRIDE)
        combined = DataProto.concat([first, extra])
    else:
        combined = first

    indices, real = [], []
    for prompt in range(len(prompts)):
        begin = prompt * DRAWS
        first_indices = list(range(begin, begin + DRAWS))
        indices.extend(first_indices)
        real.extend([True] * DRAWS)
        if prompt in uniform_positions:
            begin = len(first) + uniform_positions[prompt] * DRAWS
            indices.extend(range(begin, begin + DRAWS))
            real.extend([True] * DRAWS)
        else:
            indices.extend(first_indices)
            real.extend([False] * DRAWS)

    result = combined.select_idxs(np.array(indices))
    real = np.array(real, dtype=bool)
    result.non_tensor_batch["adaptive_real"] = real
    result.non_tensor_batch["generated_tokens"][~real] = 0
    return result, timings, {
        "stage2_groups": len(uniform), "padding_rollout_tokens": padding_tokens,
        "padding_responses": padding_responses, "real_responses": int(real.sum()),
    }


def adaptive_advantage(rewards, response_mask, real_mask, normalize):
    """Normalize over the actual 4 or 8 trajectories, then fill optimizer slots."""
    groups = rewards.sum(dim=-1).reshape(-1, SLOTS)
    mask = torch.as_tensor(real_mask, device=groups.device).reshape(-1, SLOTS)
    n = mask.sum(dim=-1, keepdim=True)
    if not bool(((n == DRAWS) | (n == SLOTS)).all()):
        raise ValueError("Malformed adaptive group")
    centered = groups - (groups * mask).sum(dim=-1, keepdim=True) / n
    if normalize:
        std = ((centered.square() * mask).sum(dim=-1, keepdim=True) / (n - 1)).sqrt()
        centered = centered / (std + 1e-6)
    advantages = centered.flatten()[:, None] * response_mask
    return advantages, advantages
