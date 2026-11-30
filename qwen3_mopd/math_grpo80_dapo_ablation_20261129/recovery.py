"""Same-policy refill recovery and atomic latest/best checkpoint publication."""
import hashlib
import json
import random
from pathlib import Path
from tempfile import mkdtemp

import numpy as np
import torch
from omegaconf import OmegaConf

from .checkpoint_retention import publish_validated_checkpoint, _validation_correct, fsdp_checkpoint_files


def file_sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(8*1024*1024), b''):
            h.update(b)
    return h.hexdigest()


class RecoveryMixin:
    def _run_identity(self):
        c = self.config
        return {
            'train_sha256': file_sha(c.data.train_files), 'validation_sha256': file_sha(c.data.val_files),
            'reward_sha256': file_sha(c.custom_reward_function.path),
            'model': str(c.actor_rollout_ref.model.path),
            'batch': c.data.train_batch_size, 'n': c.actor_rollout_ref.rollout.n,
            'prompt_length': c.data.max_prompt_length, 'response_length': c.data.max_response_length,
            'rollout': {k: OmegaConf.select(c, 'actor_rollout_ref.rollout.'+k) for k in
                ('temperature','top_p','top_k','seed','max_model_len','dtype')},
            'lr': c.actor_rollout_ref.actor.optim.lr, 'kl': c.actor_rollout_ref.actor.kl_loss_coef,
            'world_size': c.trainer.n_gpus_per_node, 'total_training_steps': self.total_training_steps,
            'actual_rollouts_per_candidate': 8, 'refill': 'exact_remaining_mixed_reward_groups',
            'candidate_epoch': True, 'optimizer_checkpoint_saved': False,
            'loss_agg_mode': c.actor_rollout_ref.actor.loss_agg_mode,
            'clip_ratio_low': c.actor_rollout_ref.actor.clip_ratio_low,
            'clip_ratio_high': c.actor_rollout_ref.actor.clip_ratio_high,
            'dynamic': c.trainer.dynamic_sampling, 'overlong': c.trainer.overlong_filtering,
        }

    def _load_checkpoint(self):
        if self.config.trainer.resume_mode != 'disable':
            raise ValueError('This fixed-eight run starts from upstream GRPO step 80 with a fresh RL optimizer')

    def _restore_dynamic_counters(self):
        self._dynamic_candidate_batches = 0
        self._dynamic_best_correct = -1
        self._dynamic_new_best = False

    def _validate(self):
        metrics = self._validate_impl()
        score = _validation_correct(Path(self.config.trainer.validation_data_dir),
                                    self.global_steps, len(self.val_dataset))
        self._dynamic_new_best = self._dynamic_candidate_batches > 0 and self.global_steps > 0 and score > self._dynamic_best_correct
        return metrics

    def _save_checkpoint(self):
        assert not self.use_critic and self.config.trainer.default_hdfs_dir is None
        assert not self._sampling.parts, 'Checkpoint only at a clean policy-update boundary'
        assert self.config.data.dataloader_num_workers == 0
        root = Path(self.config.trainer.default_local_dir)
        root.mkdir(parents=True, exist_ok=True)
        final = root/f'global_step_{self.global_steps}'
        if final.exists():
            fsdp_checkpoint_files(final, self.actor_rollout_wg.world_size)
            state = json.loads((final/'dynamic_state.json').read_text())
            assert state['completed_updates'] == self.global_steps
            return
        validation_dir = Path(self.config.trainer.validation_data_dir)
        score = _validation_correct(validation_dir, self.global_steps, len(self.val_dataset))
        staged = Path(mkdtemp(prefix=f'.saving_step_{self.global_steps}_', dir=root))
        self.actor_rollout_wg.save_checkpoint(str(staged/'actor'), None, self.global_steps, max_ckpt_to_keep=None)
        torch.save(self.train_dataloader.state_dict(), staged/'data.pt')
        torch.save({'python':random.getstate(),'numpy':np.random.get_state(),'torch':torch.get_rng_state()},
                   staged/'controller_rng.pt')
        state = {'schema_version':1, 'completed_updates':self.global_steps,
            'candidate_batches_consumed':self._dynamic_candidate_batches,
            'best_saved_correct':max(self._dynamic_best_correct, score),
            'run_identity':self._run_identity(),
            'elapsed_seconds':__import__('time').monotonic()-self._ablation_started,
            'counters':{k:getattr(self,k) for k in ('_ablation_tokens','_ablation_candidates',
                '_ablation_effective','_ablation_signal_updates')},
            'sampling_buffer_empty':True,
            'sampling_resume_note':'Model shards, cursor and worker extra saved. The checkpoint excludes optimizer states.'}
        (staged/'dynamic_state.json').write_text(json.dumps(state,indent=2)+'\n')
        publish_validated_checkpoint(staged, self.global_steps, validation_dir,
                                     self.actor_rollout_wg.world_size, len(self.val_dataset))
        self._dynamic_best_correct = state['best_saved_correct']
        self._dynamic_new_best = False
