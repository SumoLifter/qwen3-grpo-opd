"""Three independent GPU engines pull microbatches from one shared evaluation queue."""
import argparse,json,os,time,queue,hashlib,multiprocessing as mp
from pathlib import Path
from collections import Counter
SPECS=[('gsm8k','data/benchmarks/gsm8k-test.jsonl',2048),('math-500','data/benchmarks/math500-test.jsonl',2048),('mbpp','data/benchmarks/mbpp-all.jsonl',2048),('humaneval','data/benchmarks/HumanEval.jsonl',2048),('livecodebench','data/benchmarks/ready/livecodebench.jsonl',2048),('aime24','data/benchmarks/ready/aime24.jsonl',4096),('aime25','data/benchmarks/ready/aime25.jsonl',4096),('amc23','data/benchmarks/ready/amc23.jsonl',4096)]
ROOT=Path(__file__).resolve().parents[1]
def worker(gpu,model,tokenizer,jobs,events):
 os.environ['CUDA_VISIBLE_DEVICES']=str(gpu);os.environ['VLLM_WORKER_MULTIPROC_METHOD']='spawn'
 try:
  import sys
  sys.path.insert(0,str(ROOT))
  from qwen3_mopd.vllm_backend import VLLMChatBackend
  from qwen3_mopd.evaluate import _messages,_record_result
  backend=VLLMChatBackend(model,tokenizer_path=tokenizer,dtype='float16',gpu_memory_utilization=.70,max_model_len=6144,enable_thinking=False,enforce_eager=False)
  events.put(('ready',gpu))
  while True:
   task=jobs.get()
   if task is None:break
   name,budget,items=task;started=time.time();events.put(('claimed',gpu,name,[p.id for _,p in items]))
   completions=backend.chat_batch([_messages(p) for _,p in items],model=model,temperature=0.,top_p=1.,max_tokens=budget)
   assert len(completions)==len(items)
   for (index,p),completion in zip(items,completions):
    result=_record_result(p,completion,benchmark=name,isolate_network=False);result.update({'evaluation_index':index,'gpu':gpu,'max_tokens':budget});events.put(('result',name,index,result))
   events.put(('batch_done',gpu,name,len(items),round(time.time()-started,3)))
  events.put(('done',gpu))
 except BaseException as exc:
  import traceback
  events.put(('error',gpu,type(exc).__name__,str(exc)[:2000],traceback.format_exc()));raise

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--model',required=True);ap.add_argument('--tokenizer',required=True);ap.add_argument('--output-dir',required=True);ap.add_argument('--dry-run',action='store_true');args=ap.parse_args()
 import sys
 sys.path.insert(0,str(ROOT))
 from mbpp_protocol import load_benchmark
 tables={name:load_benchmark(name,ROOT/path) for name,path,_ in SPECS};assert len(tables)==8
 config={'model':args.model,'tokenizer':args.tokenizer,'benchmarks':{n:{'file':p,'sha256':hashlib.sha256((ROOT/p).read_bytes()).hexdigest(),'problems':len(tables[n]),'max_tokens':b} for n,p,b in SPECS},'decoding':{'temperature':0.,'top_p':1.,'enable_thinking':False,'dtype':'float16'},'scheduler':'one shared multiprocessing queue, 3 GPU workers, interleaved 8-problem microbatches; dynamic pull; TP1','max_model_len':6144,'batch_size':8,'lcb_protocol':'LCB-stdin-12-lite internal protocol, not official full LCB','checkpoint_selection':os.environ['MOPD_CHECKPOINT_ROLE'],'mbpp_protocol':'tested signature and test_setup_code; see ../mbpp_audit.json','source_evaluator_sha256':'031e215f543e902ed50070e8fc36694ffb0d9eaefc3de0b44d9a3ef17d15ab83'}
 if args.dry_run:print(json.dumps(config,ensure_ascii=False,indent=2));return
 out=Path(args.output_dir);out.mkdir(parents=True,exist_ok=False);(out/'manifest.json').write_text(json.dumps(config,ensure_ascii=False,indent=2)+'\n')
 ctx=mp.get_context('spawn');jobs=ctx.Queue();events=ctx.Queue();total=sum(map(len,tables.values()))
 # Round-robin benchmark chunks so easy/long benchmarks coexist in the shared pool.
 for start in range(0,max(map(len,tables.values())),8):
  for name,_,budget in SPECS:
   chunk=list(enumerate(tables[name]))[start:start+8]
   if chunk:jobs.put((name,budget,chunk))
 for _ in range(3):jobs.put(None)
 procs=[ctx.Process(target=worker,args=(gpu,args.model,args.tokenizer,jobs,events),name=f'eval-gpu{gpu}') for gpu in range(3)]
 for p in procs:p.start()
 records={n:{} for n in tables};done=set();completed=0;activity=time.monotonic();starttime=time.time()
 try:
  with (out/'request_ledger.jsonl').open('a',encoding='utf-8') as ledger:
   while len(done)<3:
    try:event=events.get(timeout=10)
    except queue.Empty:
     if any(p.exitcode is not None and p.exitcode!=0 for p in procs):raise RuntimeError('GPU worker exited unexpectedly')
     if time.monotonic()-activity>1800:raise RuntimeError('No pool activity for 30 minutes')
     continue
    activity=time.monotonic();kind=event[0]
    if kind=='result':
     _,name,index,r=event;assert index not in records[name];records[name][index]=r;completed+=1
     with (out/f'{name}.partial.jsonl').open('a',encoding='utf-8') as f:f.write(json.dumps(r,ensure_ascii=False)+'\n')
     if completed%100==0:print('completed',completed,'/',total,flush=True)
    else:
     ledger.write(json.dumps({'time':time.time(),'event':event},ensure_ascii=False)+'\n');ledger.flush()
     if kind=='done':done.add(event[1])
     elif kind=='error':raise RuntimeError(str(event))
   assert completed==total
  summaries=[]
  for name,_,budget in SPECS:
   rs=[records[name][i] for i in range(len(tables[name]))];assert len({r['id'] for r in rs})==len(rs)
   (out/f'{name}.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rs),encoding='utf-8');correct=sum(r['correct'] for r in rs);truncated=sum(r['finish_reason']=='length' for r in rs)
   summaries.append({'benchmark':name,'total':len(rs),'correct':correct,'accuracy':correct/len(rs),'truncated':truncated,'truncation_rate':truncated/len(rs),'decoding':{'temperature':0.,'top_p':1.,'max_tokens':budget},'gpu_counts':dict(Counter(r['gpu'] for r in rs))})
  (out/'summary.json').write_text(json.dumps(summaries,ensure_ascii=False,indent=2)+'\n');(out/'completed.json').write_text(json.dumps({'total':total,'seconds':time.time()-starttime,'gpus':3}));print('COMPLETE',json.dumps(summaries),flush=True)
 finally:
  for p in procs:
   p.join(timeout=10)
   if p.is_alive():p.terminate();p.join(timeout=10)
if __name__=='__main__':main()
