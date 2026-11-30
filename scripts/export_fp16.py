"""Direct FP32/FSDP -> FP16 export. Never invokes the BF16 verl merger."""
import argparse,json,shutil,hashlib
from pathlib import Path
import torch
from safetensors import safe_open
from safetensors.torch import save_file

def export(source,dest,tokenizer):
    source,dest,tokenizer=map(Path,(source,dest,tokenizer))
    if dest.exists():
        report=dest/'export_verified.json'
        if report.exists():
            r=json.loads(report.read_text());assert r['source']==str(source.resolve())
            for name,digest in r['files'].items():assert hashlib.sha256((dest/name).read_bytes()).hexdigest()==digest
            print('VERIFIED_EXISTING',dest);return
        raise RuntimeError(f'Incomplete export exists: {dest}; preserve it and use a NEW output directory')
    shards=sorted(source.glob('model_world_size_*_rank_*.pt'))
    states=[];mapping={}
    if shards:
        world=int(shards[0].name.split('_')[3]);assert len(shards)==world
        states=[torch.load(source/f'model_world_size_{world}_rank_{r}.pt',map_location='cpu',weights_only=False) for r in range(world)]
        keys=sorted(states[0]);assert all(set(s)==set(keys) for s in states)
        config_source=source/'huggingface'
    else:
        for p in source.glob('*.safetensors'):
            with safe_open(p,framework='pt') as f:
                for k in f.keys():assert k not in mapping;mapping[k]=p
        keys=sorted(mapping);config_source=source
    assert keys
    def get(k):
        if not states:
            with safe_open(mapping[k],framework='pt') as f:return f.get_tensor(k)
        ts=[s[k] for s in states];t=ts[0]
        if hasattr(t,'placements'):
            assert len(t.placements)==1
            placement=t.placements[0]
            assert all(x.placements==t.placements for x in ts)
            if placement.is_shard():
                x=torch.cat([x.to_local() for x in ts],dim=placement.dim)
                assert tuple(x.shape)==tuple(t.shape)
                return x
            assert placement.is_replicate()
            assert all(torch.equal(x.to_local(),t.to_local()) for x in ts)
            return t.to_local()
        assert all(torch.equal(x,t) for x in ts);return t
    cfg=json.loads((config_source/'config.json').read_text())
    tied=cfg.get('tie_word_embeddings',False)
    if tied and 'lm_head.weight' in keys:
        assert torch.equal(get('lm_head.weight'),get('model.embed_tokens.weight')),'Tied weights differ: inspect before exporting'
        keys.remove('lm_head.weight')
    dest.mkdir(parents=True)
    cfg['torch_dtype']='float16';(dest/'config.json').write_text(json.dumps(cfg,indent=2)+'\n')
    for p in tokenizer.iterdir():
        if p.is_file() and p.suffix in ('.json','.txt','.jinja','.model') and p.name!='config.json':shutil.copyfile(p,dest/p.name)
    pending={};size=0;index={};conversion_sq=0.;elements=0;part=0
    def flush():
        nonlocal part,pending,size
        if not pending:return
        part+=1;name=f'model-{part:05d}.safetensors'
        save_file(pending,str(dest/name),metadata={'format':'pt'})
        with safe_open(dest/name,framework='pt') as f:
            for k,v in pending.items():assert torch.equal(f.get_tensor(k),v);index[k]=name
        pending={};size=0
    for k in keys:
        raw=get(k);assert raw.dtype==torch.float32,(k,raw.dtype,'Expected original FP32 source, never BF16 intermediate')
        assert torch.isfinite(raw).all();converted=raw.half().contiguous();assert torch.isfinite(converted).all()
        for x,y in zip(raw.reshape(-1).split(1000000),converted.reshape(-1).split(1000000)):
            conversion_sq+=(x.double()-y.double()).square().sum().item()
        elements+=raw.numel();pending[k]=converted;size+=converted.numel()*2
        if size>=800000000:flush()
    flush()
    (dest/'model.safetensors.index.json').write_text(json.dumps({'metadata':{'total_size':elements*2},'weight_map':index},indent=2)+'\n')
    files={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in dest.iterdir() if p.is_file()}
    report={'source':str(source.resolve()),'dtype':'float16','direct_from_float32':True,'tied_weights_checked':tied,'tensors':len(keys),'elements':elements,'conversion_error_l2':conversion_sq**.5,'files':files}
    (dest/'export_verified.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report))
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--source',required=True);ap.add_argument('--output',required=True);ap.add_argument('--tokenizer',required=True);a=ap.parse_args();torch.set_num_threads(4);export(a.source,a.output,a.tokenizer)
