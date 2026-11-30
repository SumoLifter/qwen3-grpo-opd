"""Independently seed all eight real draws for each training prompt."""
from copy import copy
from verl.single_controller.base.decorator import Dispatch, register
from qwen3_mopd.ablation_grpo.workers import ActorRolloutRefWorker as OriginalWorker


class ActorRolloutRefWorker(OriginalWorker):
    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def init_model(self):
        super().init_model()
        if self._is_actor and self.config.actor.get("dapo_token_policy_loss", False):
            from types import MethodType
            from .token_actor import DataParallelPPOActor

            self.actor.update_policy = MethodType(DataParallelPPOActor.update_policy, self.actor)
            print("DAPO global response-token policy loss installed", flush=True)
        directory = self.config.actor.get("post_update_probe_dir")
        if self._is_actor and directory:
            import json
            from pathlib import Path
            from types import SimpleNamespace
            from qwen3_mopd.math_grpo80_dapo_ablation_20261129.post_update_probe import install

            output = Path(directory)
            arm = output / "armed.json"
            identity = json.loads(arm.read_text())["nonce"]
            receipt = install(SimpleNamespace(worker_dict={"actor": self}), arm, output, identity)
            print("post_update_probe_initialized", receipt, flush=True)

    @register(dispatch_mode=Dispatch.DP_COMPUTE_PROTO)
    def generate_sequences(self, prompts):
        seed = prompts.meta_info.pop("fixed_rollout_seed", None)
        padding_rows = prompts.non_tensor_batch.pop("fixed8_padding_row", None)
        if seed is None:
            return super().generate_sequences(prompts)
        engine = self.rollout.inference_engine
        generate = engine.generate

        def generate_with_seeds(*, prompts, sampling_params, **kwargs):
            if sampling_params.n != 8:
                raise ValueError("Fixed-eight training needs 8 vLLM completions per prompt")
            rank_seed = int(seed) + int(self.rank) * 10_000_000
            if padding_rows is not None and len(padding_rows) != len(prompts):
                raise ValueError("Rollout padding tags do not match vLLM prompts")
            per_prompt = []
            for position in range(len(prompts)):
                params = copy(sampling_params)
                params.seed = rank_seed + position * 8
                if padding_rows is not None and padding_rows[position]:
                    params.min_tokens = 0
                    params.max_tokens = 1
                per_prompt.append(params)
            return generate(prompts=prompts, sampling_params=per_prompt, **kwargs)

        try:
            engine.generate = generate_with_seeds
            return super().generate_sequences(prompts)
        finally:
            engine.generate = generate
