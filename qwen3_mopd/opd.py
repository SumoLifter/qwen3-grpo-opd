from __future__ import annotations

import torch
import torch.utils.checkpoint


def topk_renormalized_cross_entropy(
    student_logits: torch.Tensor,
    teacher_token_ids: torch.Tensor,
    teacher_logprobs: torch.Tensor,
    response_mask: torch.Tensor,
) -> torch.Tensor:
    if student_logits.ndim != 3 or student_logits.shape[:2] != teacher_token_ids.shape[:2]:
        raise ValueError("expected student logits [batch, response, vocab] aligned to teacher IDs")
    if teacher_logprobs.shape != teacher_token_ids.shape:
        raise ValueError("teacher token IDs and logprobs must have the same shape")
    if response_mask.shape != teacher_token_ids.shape[:2]:
        raise ValueError("response mask must align to teacher token positions")
    if teacher_token_ids.shape[-1] < 1:
        raise ValueError("top-k teacher distributions must not be empty")
    if not torch.any(response_mask):
        raise ValueError("response mask must select at least one token")

    teacher_log_weights = teacher_logprobs.float() - torch.logsumexp(
        teacher_logprobs.float(), dim=-1, keepdim=True
    )
    student_logprobs = torch.log_softmax(student_logits.float(), dim=-1)
    selected_logprobs = student_logprobs.gather(-1, teacher_token_ids)
    token_losses = -(teacher_log_weights.exp() * selected_logprobs).sum(dim=-1)
    mask = response_mask.to(token_losses.dtype)
    return (token_losses * mask).sum() / mask.sum()


def _masked_loss_chunk(student_logits_chunk, teacher_token_ids_chunk, teacher_log_weights_chunk):
    """Per-position distilled loss for a response chunk.

    Sanitizes student logits before log_softmax (an inf/NaN logit row would
    produce NaN in log_softmax's backward even where the loss masks that
    position out; masked positions are excluded by the caller, so the
    substituted finite values never influence the objective) and flags rows
    that were non-finite before sanitization.
    """
    clean = torch.nan_to_num(student_logits_chunk.float(), nan=0.0, posinf=3.0e4, neginf=-3.0e4)
    broken = ~torch.isfinite(student_logits_chunk).all(dim=-1)
    student_logprobs = torch.log_softmax(clean, dim=-1)
    selected = student_logprobs.gather(-1, teacher_token_ids_chunk)
    token_losses = -(teacher_log_weights_chunk.exp() * selected).sum(dim=-1)
    return token_losses, broken


def topk_renormalized_cross_entropy_finite_masked(
    student_logits: torch.Tensor,
    teacher_token_ids: torch.Tensor,
    teacher_logprobs: torch.Tensor,
    response_mask: torch.Tensor,
    chunk_size: int = 256,
):
    """Same objective as topk_renormalized_cross_entropy, but token positions
    whose loss is non-finite (e.g. fp16 forward overflow on degenerate long
    responses) are excluded instead of poisoning the whole mean, and the
    [response, vocab] log_softmax transients are chunked + recomputed in
    backward so a 2048-token response stays inside a V100's memory budget.

    Returns (mean_loss, finite_token_count). Raises if no token survives.
    """
    if student_logits.ndim != 3 or student_logits.shape[:2] != teacher_token_ids.shape[:2]:
        raise ValueError("expected student logits [batch, response, vocab] aligned to teacher IDs")
    teacher_log_weights = teacher_logprobs.float() - torch.logsumexp(
        teacher_logprobs.float(), dim=-1, keepdim=True
    )
    length = student_logits.shape[1]
    token_losses = []
    broken_all = []
    for start in range(0, length, chunk_size):
        end = min(start + chunk_size, length)
        chunk_losses, chunk_broken = torch.utils.checkpoint.checkpoint(
            _masked_loss_chunk,
            student_logits[:, start:end, :],
            teacher_token_ids[:, start:end, :],
            teacher_log_weights[:, start:end, :],
            use_reentrant=False,
        )
        token_losses.append(chunk_losses)
        broken_all.append(chunk_broken)
    token_losses = torch.cat(token_losses, dim=1)
    broken = torch.cat(broken_all, dim=1)
    finite = (~broken) & torch.isfinite(token_losses) & response_mask
    if not torch.any(finite):
        raise ValueError("no finite teacher-distilled token positions")
    token_losses = torch.where(finite, token_losses, torch.zeros_like(token_losses))
    mask = finite.to(token_losses.dtype)
    return (token_losses * mask).sum() / mask.sum(), int(finite.sum().item())
