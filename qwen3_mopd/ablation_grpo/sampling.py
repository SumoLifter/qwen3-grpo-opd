"""Bounded same-policy group collection; entire truncated responses are excluded.

T5 uses valid-only group normalization, NOT loss-only DAPO masking. All 8 rows
remain in selected groups for DP shape consistency; invalid rows get zero loss.
"""
import numpy as np
import torch
from verl import DataProto

def valid_advantage(scores, uids, response_mask, reasons):
    valid=torch.tensor([x=='stop' for x in reasons],device=scores.device)
    out=torch.zeros_like(scores)
    for uid in dict.fromkeys(uids):
        idx=torch.tensor(np.flatnonzero(np.asarray(uids)==uid),device=scores.device)
        idx=idx[valid[idx]]
        if len(idx)>=2:
            s=scores[idx];out[idx]=(s-s.mean())/(s.std(unbiased=True)+1e-6)
    mask=response_mask*valid[:,None]
    return mask,out[:,None]*mask

class SamplingWindow:
    def __init__(self,target,n,dynamic,overlong,cap):
        self.target,self.n,self.dynamic,self.overlong,self.cap=target,n,dynamic,overlong,cap
        self.parts=[];self.rounds=0;self.tokens=0;self.last_tokens=0
    def add(self,batch,ids):
        assert len(batch)==len(ids)*self.n
        scores=batch.batch['token_level_scores'].sum(-1).tolist()
        reasons=batch.non_tensor_batch['finish_reason']
        assert set(reasons)<= {'stop','length'},set(reasons)
        selected=[];labels=[]
        for j,identifier in enumerate(ids):
            inds=list(range(j*self.n,(j+1)*self.n))
            assert all(x['id']==identifier for x in batch.non_tensor_batch['extra_info'][inds])
            valid=[i for i in inds if not self.overlong or reasons[i]=='stop']
            effective=len(valid)>=2 and max(scores[i] for i in valid)>min(scores[i] for i in valid)
            labels.append({'id':identifier,'effective':effective,'valid_responses':len(valid),'truncated':sum(reasons[i]=='length' for i in inds),'scores':[scores[i] for i in inds]})
            if effective or not self.dynamic:selected.extend(inds)
        self.rounds+=1;self.tokens+=int(sum(batch.non_tensor_batch['generated_tokens']))
        if selected:self.parts.append(batch.select_idxs(np.array(selected)))
        count=sum(len(x) for x in self.parts)//self.n
        record={'groups':labels,'effective_groups':sum(x['effective'] for x in labels),'candidate_groups':len(ids),'round':self.rounds,'buffer_groups':count,'cap_reached':self.rounds>=self.cap}
        if self.dynamic and count<self.target:return None,record
        assert self.parts
        out=DataProto.concat(self.parts)
        keep=min(self.target,count)*self.n
        record['surplus_groups_discarded']=max(0,count-self.target)
        record['selected_ids']=[x['id'] for x in out.non_tensor_batch['extra_info'][:keep:self.n]]
        out=out.select_idxs(np.arange(keep))
        self.parts=[];self.rounds=0;self.last_tokens=self.tokens;self.tokens=0
        return out,record
