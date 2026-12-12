"""Portable D16 update for a Qwen-style causal LM.

The caller samples four fresh responses per training task, runs an isolated
judge, flags repeated tails and rechecks the screening references. This module
does not execute generated programs or read a model, task bank or test split.
"""
from contextlib import nullcontext
from dataclasses import dataclass
from typing import Tuple

import torch
from torch.utils.checkpoint import checkpoint


@dataclass(frozen=True)
class Attempt:
    task: str
    ids: Tuple[int, ...]  # original answer token IDs, including natural EOS
    text: str
    passed: bool
    feedback: str = ""
    repeated: bool = False
    capped: bool = False


def eligible(row, eos):
    return (not row.capped and not row.repeated and len(row.ids) >= 2
            and row.ids[-1] in eos and bool(row.text.strip()))


def reference_for_screen(group, eos):
    """Select a candidate for independent re-execution before admitting a task."""
    if len(group) != 4 or len({a.task for a in group}) != 1:
        raise ValueError("screen four attempts on the same problem")
    if not 1 <= sum(a.passed for a in group) <= 3:
        return None
    return min((a for a in group if a.passed and eligible(a, eos) and len(a.ids) <= 768),
               key=lambda a: len(a.ids), default=None)


def make_examples(messages, attempts, rechecked, render, eos=(151645, 151643)):
    """Return (student prompt, teacher prompt, shared answer) token sequences.

    render(messages) uses the student's chat template with a generation prompt.
    rechecked is the shortest eligible screening success after a second test run.
    """
    if len(attempts) != 4 or any(a.task != rechecked.task for a in attempts):
        raise ValueError("online responses and screening reference must share a task")
    if not rechecked.passed or not eligible(rechecked, eos) or len(rechecked.ids) > 768:
        raise ValueError("invalid reference")
    if not messages or messages[-1]["role"] != "user":
        raise ValueError("expected a final user turn")
    student_prompt = tuple(render(messages))
    usable = [a for a in attempts if eligible(a, eos)]
    best = min((a for a in usable if a.passed), key=lambda a: len(a.ids), default=rechecked)
    examples = []
    for row in usable:
        ref = row if row.passed else best
        hints = ["A previous program for this task passed all the available training tests.\n" + ref.text]
        cues = ("Expected stdout:", "assert ", "program raised ", "failed to parse:", "timeout")
        if not row.passed and any(tag in row.feedback for tag in cues):
            hints.append("A different attempt failed a check. This is the execution result for that attempt:\n"
                         + row.feedback)
        hint = "\n\n".join(hints + ["Solve the original task independently."])
        last = dict(messages[-1], content=messages[-1]["content"] + "\n\n" + hint)
        teacher_prompt = tuple(render([*messages[:-1], last]))
        examples.append((student_prompt, teacher_prompt, row.ids))
    return examples


def answer_hidden(model, prompt, answer):
    """Causal shift is local to each prompt, even when their lengths differ."""
    if not prompt or not answer:
        raise ValueError("an answer and a prompt are required")
    device = next(model.parameters()).device
    ids = torch.tensor([[*prompt, *answer[:-1]]], dtype=torch.long, device=device)
    hidden = model.model(input_ids=ids, use_cache=False).last_hidden_state
    aligned = hidden[0, len(prompt) - 1:]
    if aligned.shape[0] != len(answer):
        raise ValueError("one prediction is required for every answer token")
    return aligned


def kl_terms(student_logits, teacher_logits, k=20):
    """Return per-position training KL and detached full-vocabulary diagnostics."""
    if student_logits.shape != teacher_logits.shape or not 0 < k < student_logits.shape[-1]:
        raise ValueError("expected aligned logits and an explicit nonempty tail")
    p = student_logits.float().log_softmax(-1)
    q = teacher_logits.detach().float().log_softmax(-1)
    idx = p.detach().topk(k, dim=-1).indices

    def bucket(logp):
        head = logp.gather(-1, idx)
        # Do not subtract a rounded probability sum from one.
        tail = logp.scatter(-1, idx, -torch.inf).logsumexp(-1, keepdim=True)
        return torch.cat((head, tail), dim=-1)

    s, t = bucket(p), bucket(q)
    loss = (s.exp() * (s - t)).sum(-1)
    with torch.no_grad():
        full_reverse = (p.exp() * (p - q)).sum(-1)
        full_forward = (q.exp() * (q - p)).sum(-1)
    return loss, full_reverse, full_forward


@torch.no_grad()
def topk_metrics(student_logits, teacher_logits, k=20):
    """Use only the first, middle and final positions for these two measures."""
    a = student_logits.float().topk(k, dim=-1).indices
    b = teacher_logits.float().topk(k, dim=-1).indices
    overlap = (a.unsqueeze(-1) == b.unsqueeze(-2)).any(-1).float().mean(-1)
    coverage = teacher_logits.float().softmax(-1).gather(-1, a).sum(-1)
    return overlap.mean(), coverage.mean()


def update(student, teacher, optimizer, examples, chunk_size=64, k=20, ema_rate=0.01):
    """One fresh, equally weighted batch. Both models have FP32 master parameters."""
    if not examples or chunk_size < 1 or not 0 <= ema_rate <= 1:
        raise ValueError("invalid update parameters or empty batch")
    sp = dict(student.named_parameters())
    tp = dict(teacher.named_parameters())
    if sp.keys() != tp.keys() or any(
        sp[n].shape != tp[n].shape or sp[n].device != tp[n].device
        or sp[n].dtype != torch.float32 or tp[n].dtype != torch.float32
        or sp[n].data_ptr() == tp[n].data_ptr() for n in sp
    ):
        raise ValueError("expected distinct matching FP32 student and teacher parameters")

    student.train()
    teacher.eval().requires_grad_(False)
    optimizer.zero_grad(set_to_none=True)
    device = next(student.parameters()).device
    stats = []

    def project(sh, th):
        with torch.no_grad():
            teacher_logits = teacher.lm_head(th)
        terms = kl_terms(student.lm_head(sh), teacher_logits, k)
        return torch.stack([v.sum() for v in terms])

    for s_prompt, t_prompt, answer in examples:
        amp = (torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False)
               if device.type == "cuda" else nullcontext())
        with amp:
            with torch.no_grad():
                th = answer_hidden(teacher, t_prompt, answer)
            sh = answer_hidden(student, s_prompt, answer)
            with torch.no_grad():
                positions = sorted({0, len(answer) // 2, len(answer) - 1})
                overlap, coverage = topk_metrics(
                    student.lm_head(sh[positions]), teacher.lm_head(th[positions]), k)
            blocks = [checkpoint(project, a, b, use_reentrant=False, preserve_rng_state=False)
                      for a, b in zip(sh.split(chunk_size), th.split(chunk_size))]
            values = torch.stack(blocks).sum(0) / len(answer)
        (values[0] / len(examples)).backward()
        stats.append(torch.cat((values.detach(), torch.stack((overlap, coverage)))))

    norm = torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0, error_if_nonfinite=True)
    if norm.item() == 0:
        raise FloatingPointError("no student gradient")
    optimizer.step()
    with torch.no_grad():
        for name, parameter in sp.items():
            tp[name].lerp_(parameter, ema_rate)
    metrics = ("loss", "reverse_kl", "forward_kl", "topk_overlap", "teacher_coverage")
    return dict(zip(metrics, torch.stack(stats).mean(0).tolist()), grad_norm=norm.item())
