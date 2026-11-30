"""Apply exactly one shared-sequence-mean AdamW update with one of two losses."""
import argparse
import math
from pathlib import Path
from statistics import mean
import time

import numpy as np
import torch
import torch.utils.checkpoint
from safetensors import safe_open
from transformers import AutoModelForCausalLM, AutoTokenizer
from verl.trainer.ppo.core_algos import compute_grpo_outcome_advantage, compute_policy_loss
from freeze_and_score import OUT, BASE, OLD, read, write, digest

LR = 1e-6
SCALE = 64.
CLIP = 1.
SEED = 2026113010

def original_spans(probes):
    source = OLD / "paired_continuation_24/panel.json"
    made = {row["id"]: row for row in read(source)["records"]}
    result = []
    for row in probes:
        record = made[row["id"]]
        o = row["offset"]
        suffixes = {}
        for side in ("clean", "error"):
            ids = record["arms"][side]["ids"]
            assert record["prompt_ids"] + ids[:o] == row["prompt"] and ids[o] == row[side]
            suffixes[side] = ids[o:]
        result.append({**row, "suffixes": suffixes})
    return result, digest(source)

def probe(model, rows):
    model.eval()
    data = []
    with torch.inference_mode():
        for p in rows:
            device = next(model.parameters()).device
            ids = torch.tensor([p["prompt"]], device=device)
            # Float32 weights and forward preserve one-step changes below one half-precision ULP.
            z = model(ids, use_cache=False, logits_to_keep=1).logits[0, 0].float()
            lp = z.log_softmax(dim=-1)
            a, b = p["clean"], p["error"]
            span = {}
            for side in ("clean", "error"):
                rest = p["suffixes"][side]
                context = torch.tensor([p["prompt"] + rest[:-1]], device=device)
                conditional = model(context, use_cache=False, logits_to_keep=len(rest)).logits[0].float()
                targets = torch.tensor(rest, device=device)
                values = conditional.log_softmax(-1).gather(-1, targets[:, None]).flatten()
                span[side] = dict(tokens=len(rest), logp_sum=float(values.sum()), logp_mean=float(values.mean()))
            data.append(dict(id=p["id"], number=p["number"], type=p["type"], clean=a, error=b,
                             clean_unit=p["clean_unit"], error_unit=p["error_unit"],
                             clean_logp=float(lp[a]), error_logp=float(lp[b]), margin=float(z[a] - z[b]),
                             clean_rank=int((z > z[a]).sum()) + 1, error_rank=int((z > z[b]).sum()) + 1,
                             span=span))
    return data

def weight_drift(model, base_dir):
    keys = read(base_dir / "model.safetensors.index.json")["weight_map"]
    parameters = dict(model.named_parameters())
    assert set(parameters) == set(keys)
    before2, step2, max_abs, elements, moved = 0., 0., 0., 0, 0
    with torch.no_grad():
        for filename in sorted(set(keys.values())):
            with safe_open(base_dir / filename, framework="pt", device="cpu") as source:
                for key in sorted(k for k in keys if keys[k] == filename):
                    a, b = source.get_tensor(key), parameters[key]
                    assert a.shape == b.shape and a.dtype == b.dtype == torch.float32 and b.device.type == "cpu"
                    elements += a.numel()
                    for x, y in zip(a.flatten().split(1_000_000), b.flatten().split(1_000_000), strict=True):
                        x, y = x.double(), y.double()
                        delta = y - x
                        before2 += x.square().sum().item()
                        step2 += delta.square().sum().item()
                        max_abs = max(max_abs, delta.abs().max().item())
                        moved += int(delta.count_nonzero())
    assert elements == 1720574976 and 0 < step2 < math.inf
    return dict(elements=elements, changed_elements=moved, relative_l2=math.sqrt(step2/before2),
                max_abs_delta=max_abs, delta_l2=math.sqrt(step2))

def log_probs(logits, ids, teacher_ids):
    lp = logits.float().log_softmax(dim=-1)
    return lp.gather(-1, ids.unsqueeze(-1)).squeeze(-1), lp.gather(-1, teacher_ids)

def one():
    cli = argparse.ArgumentParser()
    cli.add_argument("arm", choices=("grpo", "opd"))
    args = cli.parse_args()
    output = OUT / args.arm
    assert not output.exists()
    assert torch.cuda.device_count() == 1 and torch.cuda.get_device_capability()[0] == 7
    assert torch.cuda.mem_get_info()[0] > 29 * 2**30
    output.mkdir()
    torch.set_num_threads(3)
    torch.manual_seed(SEED)
    started = time.monotonic()
    raw = OUT / "frozen_batch.json"
    frozen = read(raw)
    targets_path = OUT / "teacher_targets.npz"
    targets = np.load(targets_path, allow_pickle=False)
    assert str(targets["frozen_hash"]) == digest(raw)
    t_offsets, t_ids, t_logp, actual = (targets[k] for k in ("offsets", "top", "logp", "actual"))
    batch = frozen["responses"]
    assert len(batch) == 192 and len(t_offsets) == len(batch) + 1
    count = len(batch)
    expected = frozen["student_hashes"]
    assert Path(frozen["base"]) == BASE
    assert all(digest(BASE / name) == sha for name, sha in expected.items())
    questions = np.array([r["id"] for r in batch])
    rewards = torch.tensor([r["reward"] for r in batch], dtype=torch.float32)[:, None]
    advantages, _ = compute_grpo_outcome_advantage(rewards, torch.ones_like(rewards), questions)
    config = dict(u=1, arm=args.arm, loss_batch=digest(raw), teacher_targets=digest(targets_path), n=count,
                  parameter_dtype="float32", forward_dtype="amp float16", seed=SEED, grad_rescale=SCALE,
                  sequence_agg="one mean per trajectory, uniform average over all 192",
                  mask="exact archived response token IDs including emitted EOS, no padding or reply truncation weights",
                  optimizer="torch AdamW CPU FP32, fresh state, foreach=False", lr=LR, betas=[.9,.999],
                  eps=1e-8, weight_decay=.01, max_grad_norm=CLIP, initial_reference_kl_gradient=0.,
                  old_policy="same initial policy evaluated in same forward pass, detached; ratios exactly one")
    probes, panel_digest = original_spans(read(OUT / "frozen_probes.json")["probes"])
    write(output / "config.json", {**config, "math_probe_panel_sha256": panel_digest})
    print("loading canonical starting model", flush=True)
    model = AutoModelForCausalLM.from_pretrained(BASE, local_files_only=True, torch_dtype=torch.float32,
                                                attn_implementation="sdpa").to("cuda")
    assert model.config.attention_dropout == 0
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    write(output / "probes_before.json", probe(model, probes))
    model.train()
    metrics = []
    for i, row in enumerate(batch):
        p, r = row["prompt"], row["response"]
        start, end = t_offsets[i:i+2]
        assert len(r) == end-start and actual[start:end].tolist() == r
        inputs = torch.tensor([p + r], device="cuda")
        response = inputs[:, -len(r):]
        top = torch.as_tensor(t_ids[start:end], device="cuda", dtype=torch.long)[None]
        teacher_weight = torch.as_tensor(t_logp[start:end], device="cuda", dtype=torch.float32).softmax(-1)[None]
        with torch.autocast("cuda", dtype=torch.float16):
            logits = model(inputs, use_cache=False, logits_to_keep=len(r)+1).logits[:, :-1]
        assert logits.shape[:2] == response.shape and bool(torch.isfinite(logits).all())
        # Checkpoint a shared full-vocabulary log-softmax, limiting backward memory per token chunk.
        pieces = [torch.utils.checkpoint.checkpoint(log_probs, logits[:, j:j+256], response[:, j:j+256],
                  top[:, j:j+256], use_reentrant=False, preserve_rng_state=False) for j in range(0, len(r), 256)]
        actual_lp = torch.cat([a for a, _ in pieces], dim=1)
        teacher_lp = torch.cat([b for _, b in pieces], dim=1)
        advantage = advantages[i, 0].to(device="cuda").expand_as(actual_lp)
        mask = torch.ones_like(actual_lp)
        pg, clip, kl, _ = compute_policy_loss(actual_lp.detach(), actual_lp, advantage, mask,
                         cliprange_low=.2, cliprange_high=.28, loss_agg_mode="seq-mean-token-mean")
        kd = -(teacher_weight * teacher_lp).sum(-1).mean()
        assert float(clip) == float(kl) == 0.
        values = [float(x.detach()) for x in (pg, kd, actual_lp.mean())]
        assert all(math.isfinite(x) for x in values)
        loss = pg if args.arm == "grpo" else kd
        (loss * (SCALE / count)).backward()
        del inputs, logits, response, actual_lp, teacher_lp, pg, kd, pieces, loss
        metrics.append(dict(id=row["id"], draw=row["draw"], reward=row["reward"], tokens=len(r),
                            advantage=float(advantages[i,0]), grpo_loss=values[0], opd_loss=values[1],
                            actual_logp=values[2]))
        if (i+1) % 8 == 0:
            print(f"{args.arm} backward {i+1}/{count}", flush=True)
    for parameter in model.parameters():
        assert parameter.grad is not None
        parameter.grad.div_(SCALE)
    norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), CLIP, error_if_nonfinite=True))
    assert 0 < norm < math.inf
    write(output / "before_step.json", dict(gradient_norm=norm, trajectories=metrics,
          objective_mean=dict(grpo=mean(r["grpo_loss"] for r in metrics), opd=mean(r["opd_loss"] for r in metrics))))
    model.to("cpu")
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, betas=(.9,.999), eps=1e-8,
                                 weight_decay=.01, foreach=False, fused=False)
    assert not optimizer.state
    optimizer.step()
    assert len(optimizer.state) == len(list(model.parameters()))
    assert set(float(v["step"]) for v in optimizer.state.values()) == {1.}
    optimizer.zero_grad(set_to_none=True)
    del optimizer
    displacement = weight_drift(model, BASE)
    state = output / "model"
    model.save_pretrained(state, safe_serialization=True, max_shard_size="5GB")
    AutoTokenizer.from_pretrained(BASE, local_files_only=True).save_pretrained(state)
    model.to("cuda")
    write(output / "probes_after.json", probe(model, probes))
    shard_paths = sorted(state.glob("*.safetensors"))
    write(output / "complete.json", dict(updates=1, batch_hash=config["loss_batch"], gradient_norm=norm,
          drift=displacement, seconds=time.monotonic()-started, sha256={p.name:digest(p) for p in shard_paths}))
    print(args.arm, "completed exactly one optimizer step", displacement, flush=True)

if __name__ == "__main__":
    one()
