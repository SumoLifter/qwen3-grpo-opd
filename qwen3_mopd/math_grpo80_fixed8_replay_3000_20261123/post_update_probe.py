"""Opt-in post-AdamW log-probability audit for a running fixed-eight GRPO actor."""
from functools import wraps
import json
from pathlib import Path
import time

import torch
import torch.distributed as dist
from verl.utils.device import get_device_id
from verl.utils.fsdp_utils import fsdp_version


def optimizer_step(worker, allow_pristine=False):
    value = next((s.get("step") for s in worker.actor_optimizer.state.values() if "step" in s), None)
    if value is None and allow_pristine and not worker.actor_optimizer.state:
        return 0
    if value is None:
        raise ValueError("No initialized AdamW step counter")
    return int(value.item()) if hasattr(value,"item") else int(value)


def summarize(old, new, mask, advantage, low, high, dual_clip):
    """Use the same sequence weighting as one-sequence PPO microbatches."""
    mask = mask.bool()
    count = mask.sum(-1).clamp_min(1)

    def sequence_mean(matrix):
        return float((matrix.masked_fill(~mask,0).sum(-1) / count).mean().item())

    delta = (new.float()-old.float()).clamp(-20,20)
    ratio = delta.exp()
    loss = -advantage.float()*ratio
    clipped_loss = -advantage.float()*ratio.clamp(1-low,1+high)
    low_loss = -advantage.float()*dual_clip
    return {
        "actor/post_update_ppo_kl":sequence_mean(-delta),
        "actor/post_update_low_var_kl":sequence_mean(delta.expm1()-delta),
        "actor/post_update_pg_clipfrac":sequence_mean(clipped_loss.gt(loss).float()),
        "actor/post_update_pg_clipfrac_lower":sequence_mean(
            (torch.maximum(loss,clipped_loss).gt(low_loss) & advantage.lt(0)).float()),
        "actor/post_update_ratio_outside_clip":sequence_mean(
            ((ratio<1-low) | (ratio>1+high)).float()),
        "actor/post_update_mean_abs_logp_delta":sequence_mean(delta.abs()),
    }


def select_actor(holder):
    actors=[v for v in holder.worker_dict.values() if getattr(v,"_is_actor",False)]
    if len(actors)!=1:
        raise ValueError(f"Unexpected actor roster: {tuple(holder.worker_dict)}")
    actor=actors[0]
    if (actor.world_size!=3 or actor.config.actor.ppo_mini_batch_size!=64
            or actor.config.actor.ppo_epochs!=1 or actor.config.actor.ppo_micro_batch_size_per_gpu!=1
            or actor.config.rollout.log_prob_micro_batch_size_per_gpu!=1
            or actor.config.rollout.log_prob_use_dynamic_bsz
            or actor._is_offload_param or actor._is_offload_optimizer
            or fsdp_version(actor.actor.actor_module)!=1):
        raise ValueError("Probe supports the deployed three-rank fixed-eight configuration")
    return actor


def status(holder):
    w=select_actor(holder)
    return {"rank":int(w.rank),"world_size":int(w.world_size),
            "adam_step":optimizer_step(w,allow_pristine=True),"scheduler_step":int(w.actor_lr_scheduler.last_epoch),
            "passive_probe_installed":hasattr(w.actor,"_fixed8_post_update_probe")}


def write_record(directory, record):
    path=directory/f"step_{record['step']:04d}_rank_{record['rank']}.json"
    temp=path.with_suffix(".tmp")
    temp.write_text(json.dumps(record,sort_keys=True,allow_nan=False)+"\n")
    temp.replace(path)


def prepare_forward(worker, data):
    rollout=worker.config.rollout
    result=data.select(batch_keys=["responses","input_ids","attention_mask","position_ids"])
    result.meta_info={"temperature":float(rollout.temperature),"micro_batch_size":1,"use_dynamic_bsz":False}
    return result.to(get_device_id())


def install(holder, arm_path, output_path, nonce):
    """Install a passive callback. The controller arms it only after all ranks acknowledge."""
    worker=select_actor(holder)
    actor=worker.actor
    arm_path=Path(arm_path)
    output_path=Path(output_path)
    identity=actor.__dict__.get("_fixed8_post_update_probe")
    if identity is not None:
        if identity!=nonce:
            raise ValueError("A different post-update probe is already installed")
        return status(holder)

    original=actor.update_policy
    actor_config=worker.config.actor
    limit=float(actor_config.clip_ratio)
    low=float(actor_config.clip_ratio_low if actor_config.clip_ratio_low is not None else limit)
    high=float(actor_config.clip_ratio_high if actor_config.clip_ratio_high is not None else limit)
    dual=float(actor_config.get("clip_ratio_c",3.0))

    @wraps(original)
    def wrapped(data):
        step=int(worker.actor_lr_scheduler.last_epoch)+1
        plan=json.loads(arm_path.read_text()) if arm_path.is_file() else None
        active=(plan is not None and plan["nonce"]==nonce and plan["first_step"]<=step)
        if not active:
            return original(data=data)

        before=optimizer_step(worker,allow_pristine=True)
        metrics=original(data=data)
        started=time.monotonic()
        after=optimizer_step(worker)
        local_ok=(before+1==after==step and len(data)==64
                  and all(k in data.batch for k in ("old_log_probs","responses","input_ids","attention_mask","position_ids","advantages"))
                  and not data.meta_info.get("multi_turn",False)
                  and "ablation_loss_mask" not in data.batch)
        # With the hook armed on all ranks well ahead of this step, make a
        # common decision before starting FSDP inference.
        gate=torch.tensor([int(local_ok),step,-step],dtype=torch.int64,
                          device=torch.device("cuda",torch.cuda.current_device()))
        dist.all_reduce(gate,op=dist.ReduceOp.MIN)
        agreed,earliest,minus_latest=gate.tolist()
        record={"step":step,"rank":int(worker.rank),"adam_before":before,"adam_after":after}
        if not agreed or earliest!=-minus_latest:
            write_record(output_path,record|{"state":"skipped","local_preconditions":local_ok})
            return metrics

        old=data.batch["old_log_probs"]
        length=data.batch["responses"].shape[-1]
        mask=data.batch["attention_mask"][:,-length:]
        advantages=data.batch["advantages"]
        model=actor.actor_module
        training=model.training
        forward=prepare_forward(worker,data)
        try:
            with torch.no_grad():
                post,_=actor.compute_log_prob(forward,calculate_entropy=False)
                post=post.to("cpu")
            model._handle.reshard(True)
        finally:
            model.train(training)
        results=summarize(old.cpu(),post,mask.cpu(),advantages.cpu(),low,high,dual)
        results["actor/post_update_recompute_s"]=time.monotonic()-started
        write_record(output_path,record|{"state":"measured","responses":len(data),
                     "response_tokens":int(mask.sum()),"metrics":results})
        metrics.update({k:[v] for k,v in results.items()})
        return metrics

    actor.update_policy=wrapped
    actor._fixed8_post_update_probe=nonce
    return status(holder)
