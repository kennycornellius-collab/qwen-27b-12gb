"""humaneval_x.py MODEL ARM NP [STREAM_MiB] [N_DRAFT] -> 164 HumanEval problems (greedy, thinking off, same prompt as humaneval_gen.py), NP at a time
-> results/humaneval_x_MODEL_ARM.jsonl. Quality only: with NP > 1 the per-request speed means nothing."""
import gzip,json,os,sys,time; from concurrent.futures import ThreadPoolExecutor
import xmodel as X
m,arm,np=sys.argv[1],sys.argv[2],int(sys.argv[3]); mib=int(sys.argv[4]) if len(sys.argv)>4 else 0; n=int(sys.argv[5]) if len(sys.argv)>5 else 3
tag=f"x_{m}_{arm}"; OUT=f"{X.R}results/humaneval_{tag}.jsonl"; P=[json.loads(l) for l in gzip.open(X.R+"data/HumanEval.jsonl.gz","rt",encoding="utf8")]
orig=X.command
def cmd(*a,**k):
    c,e,s=orig(*a,ctx=max(8192,2816*np),**{x:y for x,y in k.items() if x!="ctx"}); c[c.index("-np")+1]=str(np)
    if np>1: c+=["--no-kv-unified"]
    return c,e,s
X.command=cmd; p,_,mib,_=X.start("he_"+tag,m,arm,mib,n); t=time.time()
def one(q):
    c,x=X.ask("Complete this Python function. Reply with the full function, including any imports, in one ```python code block and nothing else.\n\n```python\n"+q["prompt"]+"```",max_tokens=2048,temperature=0)
    return dict(task_id=q["task_id"],text=c["message"]["content"],finish=c["finish_reason"],n=x["predicted_n"],ms=x["predicted_ms"])
try:
    have=[json.loads(l) for l in open(OUT,encoding="utf8")] if os.path.exists(OUT) else []; done={x["task_id"] for x in have}; r=[]   # resumes
    with ThreadPoolExecutor(np) as ex, open(OUT,"a",encoding="utf8") as f:
        for x in ex.map(one,[q for q in P if q["task_id"] not in done]): r.append(x); f.write(json.dumps(x)+"\n"); f.flush()
    k=sum(x["n"] for x in r); print(f"{tag}: {k} tokens in {time.time()-t:.0f}s, per request {k/sum(x['ms'] for x in r)*1000:.1f} t/s, cut off {sum(x['finish']!='stop' for x in r)}",flush=True)
finally: p.kill(); p.wait(); time.sleep(1)
