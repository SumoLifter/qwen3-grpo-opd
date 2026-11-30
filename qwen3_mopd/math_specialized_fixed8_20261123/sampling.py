"""Same-policy adaptive generation sizes; never carry trajectories across updates."""
import math
from qwen3_mopd.ablation_grpo.sampling import SamplingWindow as FixedSamplingWindow, valid_advantage

class SamplingWindow(FixedSamplingWindow):
 def __init__(self,*args,**kwargs):
  super().__init__(*args,**kwargs)
  self.r_valid=1.;self.r_step=1.;self.window_candidates=0;self.window_valid=0;self.buffer_count=0
 def request_size(self):
  return self.target - self.buffer_count
 def add(self,batch,ids):
  before={'adaptive_r_valid_before':self.r_valid,'adaptive_r_step_before':self.r_step,'adaptive_remaining_before':self.target-self.buffer_count,'adaptive_requested_candidates':self.request_size()}
  out,record=super().add(batch,ids)
  for j,g in enumerate(record['groups']):g['generated_tokens']=int(sum(batch.non_tensor_batch['generated_tokens'][j*self.n:(j+1)*self.n]))
  self.window_candidates+=record['candidate_groups'];self.window_valid+=record['effective_groups']
  self.r_step=min(self.r_step,self.window_valid/self.window_candidates)
  # All-zero early batches need a finite retry size; cap at 4 target batches.
  self.r_step=max(self.r_step,1/(4*self.target))
  if out is None:self.buffer_count=record['buffer_groups']
  else:
   self.r_valid=max(1/(4*self.target),min(self.r_valid,self.window_valid/self.window_candidates));self.r_step=self.r_valid
   self.window_candidates=0;self.window_valid=0;self.buffer_count=0
  record.update(before,adaptive_r_valid_after=self.r_valid,adaptive_r_step_after=self.r_step)
  return out,record

class AdaptiveLoader:
 def __init__(self,loader,sampling):
  self.dataset=loader.dataset;self.collate_fn=loader.collate_fn;self.sampling=sampling;self.cursor=0;self.batch_start=0;self.exhausted=False
 def __len__(self):return math.ceil(len(self.dataset)/self.sampling.target)
 def __iter__(self):
  while self.cursor<len(self.dataset):
   self.batch_start=self.cursor
   n=min(self.sampling.request_size(),4*self.sampling.target,len(self.dataset)-self.cursor)
   records=[self.dataset[i] for i in range(self.cursor,self.cursor+n)]
   self.cursor+=n;self.exhausted=self.cursor==len(self.dataset)
   yield self.collate_fn(records)
 def state_dict(self):
  return {'adaptive_loader_version':1,'candidate_cursor':self.cursor,'r_valid':self.sampling.r_valid,'r_step':self.sampling.r_step,'note':'Fresh-run-only runtime; resume requires explicit adaptive-state restoration implementation.'}
