"""evalx.py NAME BUILD args... -> 5 prompt types x SEEDS seeds at temp 0.9; reports t/s per type, tokens per pass and ms per pass over all of them."""
import json,sys,time,urllib.request,subprocess,os
from paths import ROOT; name,build=sys.argv[1:3]; U="http://127.0.0.1:8099"; N=int(os.environ.get("N","120")); S=int(os.environ.get("SEEDS","2"))
P={"code":"Write a Python class implementing an LRU cache with get, put and a TTL per entry. Include docstrings and a few unit tests.",
"story":"Write a short story about a lighthouse keeper who finds a message in a bottle.",
"explain":"Explain how a refrigerator works to a curious ten year old.",
"chat":"My friend keeps cancelling plans at the last minute. How should I bring it up without starting a fight?",
"edit":"Add type hints to this code and return the full file:\n\ndef load(path, sep=','):\n    rows = []\n    with open(path) as f:\n        for line in f:\n            rows.append(line.strip().split(sep))\n    return rows\n\ndef total(rows, col):\n    s = 0\n    for r in rows[1:]:\n        s += float(r[col])\n    return s\n\ndef save(path, rows, sep=','):\n    with open(path, 'w') as f:\n        for r in rows:\n            f.write(sep.join(str(x) for x in r) + '\\n')\n"}
log=open(f"{ROOT}/logs/{name}.log","w",encoding="utf8",errors="replace")
p=subprocess.Popen([f"{ROOT}/bin/{build}/llama-server.exe","--port","8099","--host","127.0.0.1","-np","1","--no-webui",*sys.argv[3:]],stdout=log,stderr=subprocess.STDOUT)
try:
    t=time.time()
    while True:
        if p.poll() is not None or time.time()-t>200: print(name,"SERVER DIED/timeout"); sys.exit(1)
        try: urllib.request.urlopen(U+"/health",timeout=2); break
        except Exception: time.sleep(.5)
    out={}; T=[0,0,0.0]
    for k,q in P.items():
        a=[0,0.0]
        for s in range(1,S+1):
            b={"prompt":f"<|im_start|>user\n{q}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n","n_predict":N,"temperature":0.9,"top_p":1,"min_p":0.05,"top_k":0,"seed":s,"cache_prompt":False}
            m=json.load(urllib.request.urlopen(urllib.request.Request(U+"/completion",json.dumps(b).encode(),{"Content-Type":"application/json"}),timeout=240))["timings"]
            a[0]+=m["predicted_n"]; a[1]+=m["predicted_ms"]; T[0]+=m["predicted_n"]; T[1]+=m["predicted_n"]-m.get("draft_n_accepted",0); T[2]+=m["predicted_ms"]
        out[k]=a[0]/a[1]*1000
    v=subprocess.run("nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits",capture_output=True,text=True).stdout.strip()
    print(f"{name}: "+" | ".join(f"{k} {x:.1f}" for k,x in out.items())+f" || ALL {T[0]/T[2]*1000:.1f} t/s = {T[0]/T[1]:.2f} tok x {T[2]/T[1]:.1f} ms | vram {v}",flush=True)
    open(ROOT+"/results/eval.jsonl","a").write(json.dumps(dict(name=name,by=out,tps=T[0]/T[2]*1000,tpp=T[0]/T[1],ms=T[2]/T[1],args=sys.argv[3:],env={k:x for k,x in os.environ.items() if k.startswith(("LLAMA_","GGML_"))}))+"\n")
finally: p.kill(); p.wait(); time.sleep(1)
