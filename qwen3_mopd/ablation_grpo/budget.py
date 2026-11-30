"""Graceful compute-budget termination, independent of advisory calendar targets."""
import json
import time
from pathlib import Path

class BudgetStopMixin:
    def _budget_reason(self):
        if self._ablation_tokens >= self.config.trainer.get("max_rollout_tokens", 1000000000):
            return "rollout_token_budget"
        if time.monotonic()-self._ablation_started >= self.config.trainer.get("max_wall_seconds", 7200):
            return "wall_time_budget"
        return None

    def _finish_ablation(self, completed_step, reason, phase):
        # global_steps can point to the NEXT update during refill. Never label
        # the saved weights with an optimizer update that did not happen.
        self.global_steps = completed_step
        sampling = self._sampling
        pending_tokens = sampling.tokens
        pending_groups = sum(len(p) for p in sampling.parts)//sampling.n
        sampling.parts.clear()
        sampling.tokens = 0
        sampling.rounds = 0
        if self.val_reward_fn is not None and self._ablation_last_validated_step != completed_step:
            self._validate()
            self._ablation_last_validated_step = completed_step
        if self._ablation_last_saved_step != completed_step:
            self._save_checkpoint()  # propagate real failures; no false success
            self._ablation_last_saved_step = completed_step
        elapsed = time.monotonic()-self._ablation_started
        record = {
            "state": "completed", "reason": reason, "phase": phase,
            "completed_updates": completed_step,
            "pending_effective_groups_discarded": pending_groups,
            "pending_rollout_tokens_not_used_for_update": pending_tokens,
            "total_rollout_tokens": self._ablation_tokens,
            "candidate_groups": self._ablation_candidates,
            "effective_groups": self._ablation_effective,
            "elapsed_seconds": elapsed,
            "allocated_gpu_hours": elapsed*self.config.trainer.n_gpus_per_node/3600,
            "checkpoint_step": completed_step,
        }
        path = Path(self.config.trainer.default_local_dir)/"stop_summary.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(".tmp")
        temporary.write_text(json.dumps(record, indent=2)+"\n")
        temporary.replace(path)
        print("ABLATION_COMPLETED", json.dumps(record), flush=True)
        return record
