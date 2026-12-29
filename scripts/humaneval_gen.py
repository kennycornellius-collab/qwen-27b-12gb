"""humaneval_gen.py fast|q4|q3 [launch.py options] -> all 164 HumanEval problems through the launcher (greedy, thinking off) -> results/humaneval_NAME.jsonl
Resumes where it stopped."""
import gzip,json,os,subprocess,sys,time,urllib.request
from paths import R; m,A=sys.argv[1],sys.argv[2:]; tag=os.environ.get('TAG',m); U='http://127.0.0.1:8080'; OUT=f'{R}results/humaneval_{tag}.jsonl'
P=[json.loads(l) for l in gzip.open(R+'data/HumanEval.jsonl.gz','rt',encoding='utf8')]
done={json.loads(l)['task_id'] for l in open(OUT,encoding='utf8')} if os.path.exists(OUT) else set()
log=open(f'{R}logs/humaneval_{tag}.log','w'); p=subprocess.Popen([sys.executable,R+'scripts/launch.py',m,*A],stdout=log,stderr=subprocess.STDOUT)
try:
    t=time.time()
    while True:
        try: urllib.request.urlopen(U+'/health',timeout=2); break
        except Exception:
            assert p.poll() is None and time.time()-t<200,'server failed'; time.sleep(.5)
    n=ms=0; f=open(OUT,'a',encoding='utf8')
    for q in P:
        if q['task_id'] in done: continue
        b=dict(messages=[{"role":"user","content":"Complete this Python function. Reply with the full function, including any imports, in one ```python code block and nothing else.\n\n```python\n"+q['prompt']+"```"}],max_tokens=2048,temperature=0)
        r=json.load(urllib.request.urlopen(urllib.request.Request(U+'/v1/chat/completions',json.dumps(b).encode(),{'Content-Type':'application/json'}),timeout=300)); x=r['timings']
        n+=x['predicted_n']; ms+=x['predicted_ms']
        f.write(json.dumps(dict(task_id=q['task_id'],text=r['choices'][0]['message']['content'],finish=r['choices'][0]['finish_reason'],n=x['predicted_n'],ms=x['predicted_ms']))+'\n'); f.flush()
    print(f'{tag}: {n} tokens, {n/ms*1000 if ms else 0:.1f} t/s')
finally: subprocess.run(['taskkill','/PID',str(p.pid),'/T','/F'],capture_output=True)
