"""validate.py q4|q3 -> launches via launch.py; multi-seed speed, long-context recall, multi-turn chat, then stops."""
import json,subprocess,sys,time,urllib.request,statistics as st
from paths import ROOT
sys.argv,A=[sys.argv[0]],sys.argv[1:]; U="http://127.0.0.1:8080"
P=["Write a Python class implementing an LRU cache with get, put and a TTL per entry.","Write a short story about a lighthouse keeper who finds a message in a bottle.","Explain how a refrigerator works to a curious ten year old."]
def chat(ms,n=200,**k):
    r=json.load(urllib.request.urlopen(urllib.request.Request(U+"/v1/chat/completions",json.dumps(dict(messages=ms,max_tokens=n,**k)).encode(),{"Content-Type":"application/json"}),timeout=300)); return r["choices"][0]["message"]["content"],r["timings"]
log=open(f"{ROOT}/logs/validate_{A[0]}.log","w"); p=subprocess.Popen([sys.executable,ROOT+"/scripts/launch.py",*A],stdout=log,stderr=subprocess.STDOUT)
try:
    t=time.time()
    while True:
        try: urllib.request.urlopen(U+"/health",timeout=2); break
        except Exception:
            assert p.poll() is None and time.time()-t<120,"server failed"; time.sleep(.5)
    for q in P:
        s=[]
        for seed in (1,2,3): c,m=chat([{"role":"user","content":q}],150,seed=seed); s.append(m["predicted_per_second"])
        print(f"{A[0]} {q[:34]!r}: mean {st.mean(s):.1f} t/s  runs {[round(x,1) for x in s]}",flush=True)
    print("  sample:",c[:160].replace("\n"," "))
    doc="\n".join(f"Record {i}: shelf {i*7%97} holds {i*13%89} jars." + (" The vault password is MANGO-4417." if i==120 else "") for i in range(330))
    ms=[{"role":"user","content":doc+"\n\nWhat is the vault password? Then describe in 100 words what this list might be for."}]
    c,m=chat(ms,150,temperature=0); print(f"  long ctx: {m['prompt_n']} tok, pp {m['prompt_per_second']:.0f}, gen {m['predicted_per_second']:.1f} t/s, recall {'OK' if 'MANGO-4417' in c else 'FAIL'}")
    ms+=[{"role":"assistant","content":c},{"role":"user","content":"Repeat only the password."}]
    c,m=chat(ms,20,temperature=0); print(f"  turn 2: reprocessed {m['prompt_n']} tok, cached {m.get('cache_n')}, reply {c.strip()!r}")
    print("  vram",subprocess.run("nvidia-smi --query-gpu=memory.used --format=csv,noheader",capture_output=True,text=True).stdout.strip())
finally:
    subprocess.run(["taskkill","/PID",str(p.pid),"/T","/F"],capture_output=True)
