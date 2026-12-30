"""xmodel.py MODEL ARM [STREAM_MiB] [N_DRAFT] -> cross-model test: same prompts through any model's own chat template.
Arms (each adds one thing):
  stock    official build b13758, automatic GPU/CPU split, no drafting
  draft    official build + drafting (nothing of ours)
  naive    our build, STREAM_MiB of weights kept in RAM and copied to the GPU each pass, no overlap, + drafting
  overlap  naive + overlapped streaming patch
  full     overlap + shortlist drafting head (qwen35 only)
  nodraft  overlap without drafting
Reports t/s at temp 0.9 (5 prompts x 2 seeds), hashes of 3 greedy outputs, prompt speed and VRAM -> results/xmodel.jsonl"""
import hashlib,json,os,subprocess,sys,time,urllib.request
from paths import R; from hdr import parse; from evalx_prompts import P
T="models/test/"; MTP=["--spec-type","draft-mtp"]
G=[*MTP,"-md",T+"gemma-4-12b/mtp-gemma-4-12b-it.gguf","-ngld","99"]
M={"q4b-q4":(T+"qwen3.5-4b/Qwen3.5-4B-UD-Q4_K_XL.gguf",MTP),"q4b-bf16":(T+"qwen3.5-4b/Qwen3.5-4B-BF16.gguf",MTP),
 "q9b-q4":(T+"qwen3.5-9b/Qwen3.5-9B-UD-Q4_K_XL.gguf",MTP),"q9b-q8":(T+"qwen3.5-9b/Qwen3.5-9B-Q8_0.gguf",MTP),"q9b-bf16":(T+"qwen3.5-9b/Qwen3.5-9B-BF16.gguf",MTP),
 "l8b-q4":(T+"llama-3.1-8b/Llama-3.1-8B-Instruct-Q4_K_M.gguf",["--spec-type","draft-dflash","-md",T+"llama-3.1-8b-dflash/Llama-3.1-8B-Instruct-DFlash-Q4_K_M.gguf","-ngld","99"]),
 "g12b-q4":(T+"gemma-4-12b/gemma-4-12b-it-UD-Q4_K_XL.gguf",G),"g12b-q8":(T+"gemma-4-12b/gemma-4-12b-it-Q8_0.gguf",G),
 "q27b-turbo":("models/Qwen3.8-27B-Turbo-Mix.gguf",MTP)}
def spread(path,mib):
    """-ot rule keeping about MIB of evenly spread feed-forward weights in RAM"""
    kv,ts,_=parse(path); sz={n:b for n,d,t,o,b in ts}; L=max(int(n.split('.')[1]) for n in sz if n.startswith('blk.'))+1
    c=[(i,k) for i in range(L) for k in("ffn_gate","ffn_up","ffn_down") if f"blk.{i}.{k}.weight" in sz and not any(f"blk.{i}.nextn" in n for n in sz)]
    s=lambda x:sz[f"blk.{x[0]}.{x[1]}.weight"]; tot=sum(map(s,c)); assert mib*2**20<=tot,("max",tot/2**20)
    seen=taken=0; by={}
    for x in c:
        seen+=s(x)
        if taken+s(x)/2<=seen*mib*2**20/tot: taken+=s(x); by.setdefault(x[1],[]).append(x[0])
    return ",".join(f"blk\\.({'|'.join(map(str,v))})\\.{k}\\.weight=CPU" for k,v in by.items()),taken/2**20
def command(model,arm,mib=0,n=4,port=8099,ctx=8192):
    path,spec=M[model]; ours=arm in("naive","overlap","full","nodraft"); env=dict(os.environ); a=["-m",path,"-c",str(ctx),"-fa","on"]
    for k in("GGML_OP_OFFLOAD_MIN_BATCH","GGML_SCHED_STREAM_SLOTS","LLAMA_MTP_HEAD_K"): env.pop(k,None)
    if ours or (arm=="draft" and not mib): a+=["-ctk","q8_0","-ctv","q8_0","-ngl","99","-fit","off","-lm","none","-b","512","-ub","256"]
    if ours:
        env["GGML_OP_OFFLOAD_MIN_BATCH"]="1"
        if arm!="naive": env["GGML_SCHED_STREAM_SLOTS"]="2"
        if arm=="full": env["LLAMA_MTP_HEAD_K"]="98304"
        if mib: ot,mib=spread(R+path,mib); a+=["-ot",ot]
    if arm not in("stock","nodraft"): a+=[*spec,"--spec-draft-n-max",str(n),"--spec-draft-sampling","probabilistic"]
    return [f"{R}bin/{'dev' if ours else 'cu13'}/llama-server.exe","--port",str(port),"--host","127.0.0.1","-np","1","--no-webui","--reasoning","off",*a],env,mib
def ask(q,port=8099,**k):
    b=dict(messages=[{"role":"user","content":q}],cache_prompt=False,**k)
    r=json.load(urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions",json.dumps(b).encode(),{"Content-Type":"application/json"}),timeout=int(os.environ.get("ASK_TIMEOUT","300")))); return r["choices"][0],r["timings"]
def start(name,*a,port=8099,**k):
    cmd,env,mib=command(*a,port=port,**k); log=open(f"{R}logs/x_{name}.log","w",encoding="utf8",errors="replace"); p=subprocess.Popen(cmd,cwd=R,env=env,stdout=log,stderr=subprocess.STDOUT); t=time.time()
    while True:
        if p.poll() is not None or time.time()-t>300: p.kill(); sys.exit(f"{name}: SERVER FAILED, see logs/x_{name}.log")
        try: urllib.request.urlopen(f"http://127.0.0.1:{port}/health",timeout=2); return p,cmd,mib,time.time()-t
        except Exception: time.sleep(.3)
if __name__=="__main__":
    model,arm=sys.argv[1:3]; mib=int(sys.argv[3]) if len(sys.argv)>3 else 0; n=int(sys.argv[4]) if len(sys.argv)>4 else 4
    name=f"{model}_{arm}_{mib}_n{n}"; N=int(os.environ.get("N","120")); p,cmd,mib,load=start(name,model,arm,mib,n)
    try:
        ask("Say hi.",max_tokens=8); by={}; tok=pas=ms=0
        for k,q in P.items():
            a=b=0
            for s in(1,2):
                _,m=ask(q,max_tokens=N,temperature=.9,top_p=1,min_p=.05,top_k=0,seed=s); a+=m["predicted_n"]; b+=m["predicted_ms"]; pas+=m["predicted_n"]-m.get("draft_n_accepted",0)
            by[k]=round(a/b*1000,1); tok+=a; ms+=b
        g=[ask(P[k],max_tokens=N,temperature=0)[0]["message"]["content"] for k in("code","story","edit")]
        pp=ask("Summarise.\n"+"\n".join(f"Item {i}: shipment {i*37%1000} left warehouse {i%7} with {i*13%91} crates." for i in range(90)),max_tokens=1)[1]["prompt_per_second"]
        v=int(subprocess.run("nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits",capture_output=True,text=True).stdout)
        o=dict(name=name,model=model,arm=arm,mib=round(mib),n=n,tps=round(tok/ms*1000,1),by=by,tpp=round(tok/pas,2),pass_ms=round(ms/pas,1),pp=round(pp),vram=v,load=round(load),greedy=[hashlib.sha1(x.encode()).hexdigest()[:8] for x in g],text=g,cmd=cmd)
        open(R+"results/xmodel.jsonl","a",encoding="utf8").write(json.dumps(o)+"\n")
        print(f"{name}: {o['tps']} t/s {by} | {o['tpp']} tok x {o['pass_ms']} ms | pp {o['pp']} | vram {v} | stream {o['mib']} | {o['greedy']} | load {o['load']}s",flush=True)
    finally: p.kill(); p.wait(); time.sleep(1)
