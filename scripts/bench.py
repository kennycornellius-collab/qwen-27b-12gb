"""bench.py NAME BUILD [llama-server args...]  -> starts server, runs 3 fixed prompts, logs speed/VRAM/acceptance, stops it."""
import json,sys,time,urllib.request,subprocess,hashlib,os
from paths import ROOT; name,build=sys.argv[1:3]; args=sys.argv[3:]; PORT=8099
N=int(os.environ.get("N","200")); TEMP=float(os.environ.get("TEMP_","0"))
P={"code":"Write a Python class implementing an LRU cache with get, put and a TTL per entry. Include docstrings and a few unit tests.",
"prose":"Write a short story about a lighthouse keeper who finds a message in a bottle.",
"long":"Summarise the following notes.\n"+"\n".join(f"Item {i}: the shipment number {i*37%1000} left warehouse {i%7} with {i*13%91} crates." for i in range(90))}
def smi():
    return int(subprocess.run("nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits",capture_output=True,text=True).stdout)
log=open(f"{ROOT}/logs/{name}.log","w",encoding="utf8",errors="replace")
t=time.time()
p=subprocess.Popen([f"{ROOT}/bin/{build}/llama-server.exe","--port",str(PORT),"--host","127.0.0.1","-np","1","--no-webui",*args],stdout=log,stderr=subprocess.STDOUT)
try:
    while True:
        if p.poll() is not None: print(f"{name}: SERVER DIED rc={p.returncode}, see log"); sys.exit(1)
        if time.time()-t>240: print(f"{name}: load timeout"); sys.exit(1)
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health",timeout=2); break
        except Exception: time.sleep(0.5)
    load=time.time()-t; out={"name":name,"args":args,"load_s":round(load,1)}; line=[]
    for k,q in P.items():
        b={"prompt":f"<|im_start|>user\n{q}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n","n_predict":N,"temperature":TEMP,"seed":1,"cache_prompt":False,"ignore_eos":bool(os.environ.get("IGNORE_EOS"))}
        if TEMP: b.update(top_p=1,min_p=0.05,top_k=0)
        r=json.load(urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:{PORT}/completion",json.dumps(b).encode(),{"Content-Type":"application/json"}),timeout=240))
        m=r["timings"]; a=m.get("draft_n_accepted",0)/max(1,m.get("draft_n",0))
        out[k]={"gen":round(m["predicted_per_second"],2),"pp":round(m["prompt_per_second"],1),"n":m["predicted_n"],"accept":round(a,2),"sha":hashlib.sha1(r["content"].encode()).hexdigest()[:8],"text":r["content"]}
        np_=max(1,m["predicted_n"]-m.get("draft_n_accepted",0)); out[k]["pass_ms"]=round(m["predicted_ms"]/np_,1); out[k]["tpp"]=round(m["predicted_n"]/np_,2)
        line.append(f"{k} {out[k]['gen']:.1f} ({out[k]['tpp']} tok x {out[k]['pass_ms']}ms, {out[k]['sha']})")
    out["vram"]=smi()
    print(f"{name}: "+" | ".join(line)+f" | pp {out['long']['pp']:.0f} | vram {out['vram']} | load {load:.0f}s",flush=True)
    open(f"{ROOT}/results/runs.jsonl","a",encoding="utf8").write(json.dumps(out)+"\n")
finally:
    p.kill(); p.wait(); time.sleep(1)
