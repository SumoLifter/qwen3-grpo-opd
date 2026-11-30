"""The two isolated changes to the GRPO80 fixed-eight objective."""

import torch
import torch.distributed as dist


def soft_overlong_penalty(lengths, maximum, buffer):
    """DAPO's linear reward penalty in the last buffer tokens, capped at -1."""
    if not 0 < buffer < maximum:
        raise ValueError("Invalid overlong buffer")
    return -((lengths.to(torch.float32) - (maximum - buffer)) / buffer).clamp(0, 1)


def shape_training_rewards(batch, maximum, buffer, metadata):
    scores = batch.batch["token_level_scores"]
    mask = batch.batch["response_mask"]
    if not bool(mask.any(dim=1).all()):
        raise ValueError("An admitted answer has no valid response tokens")
    lengths = torch.as_tensor(batch.non_tensor_batch["generated_tokens"], device=scores.device)
    if bool((lengths > maximum).any()):
        raise ValueError("Generated answer exceeds the configured rollout cap")
    penalty = soft_overlong_penalty(lengths, maximum, buffer).to(scores.dtype)
    # Place the penalty on the last valid response token and retain binary scores for logs.
    positions = torch.arange(mask.shape[1], device=mask.device)
    end = (positions * mask).max(dim=1).values.long()
    rewards = scores.clone()
    rewards.scatter_add_(1, end[:, None], penalty[:, None])
    batch.batch["token_level_rewards"] = rewards
    metadata["sampling/overlong_penalty_mean"] = float(penalty.mean())
    metadata["sampling/overlong_penalized_fraction"] = float((penalty < 0).to(torch.float32).mean())


def global_mean_response_tokens(mini_batch, device, process_group):
    length = mini_batch["responses"].shape[-1]
    count = mini_batch["attention_mask"][:, -length:].sum(dtype=torch.float32).to(device)
    dist.all_reduce(count, group=process_group)
    mean = count / (mini_batch.batch_size[0] * dist.get_world_size(process_group))
    if float(mean) <= 0:
        raise ValueError("The global PPO minibatch has no valid response tokens")
    return mean


def weight_policy_loss(mean_loss, valid_tokens, global_mean_tokens):
    # FSDP averages ranks and the actor averages local microbatches. Multiplying
    # by this factor reduces the policy gradient over all global response tokens.
    return mean_loss * (valid_tokens / global_mean_tokens)


def verify():
    lengths = torch.tensor([300, 1638, 1640, 1843, 2048, 2050])
    expected = torch.tensor([0., 0., -2 / 410, -.5, -1., -1.])
    torch.testing.assert_close(soft_overlong_penalty(lengths, 2048, 410), expected)
    # Two equal-size ranks, unequal sequence lengths, one sequence per microbatch.
    x = torch.tensor([.2, -.3], requires_grad=True)
    tokens = [torch.stack([x[0], x[0] + x[1]]), (x[1] ** 2)[None],
              torch.stack([x[1], x[0] * 2, x[0] - x[1]]), torch.stack([x[0] + x[1], x[1]])]
    lengths = torch.tensor([len(t) for t in tokens], dtype=torch.float32)
    actual = torch.stack([weight_policy_loss(t.mean(), n, lengths.mean())
                          for t, n in zip(tokens, lengths)]).mean()
    expected = torch.cat(tokens).mean()
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(torch.autograd.grad(actual, x, retain_graph=True)[0],
                               torch.autograd.grad(expected, x)[0])
    from types import SimpleNamespace
    scores = torch.tensor([[0., 1., 0.], [0., 0., 0.]])
    batch = SimpleNamespace(
        batch={"token_level_scores": scores.clone(), "response_mask": torch.tensor([[1, 1, 0], [1, 1, 1]])},
        non_tensor_batch={"generated_tokens": [1843, 2048]},
    )
    metrics = {}
    shape_training_rewards(batch, 2048, 410, metrics)
    torch.testing.assert_close(batch.batch["token_level_scores"], scores)
    torch.testing.assert_close(batch.batch["token_level_rewards"], torch.tensor([[0., .5, 0.], [0., 0., -1.]]))
    assert metrics["sampling/overlong_penalized_fraction"] == 1


if __name__ == "__main__":
    verify()
    print("DAPO CPU checks passed")
