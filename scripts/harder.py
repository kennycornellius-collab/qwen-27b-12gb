"""harder.py gen MODEL ARM NP CTX_PER_SLOT [STREAM_MiB] [N_DRAFT]  -> answers data/harder.json (greedy, thinking off) -> results/harder_MODEL_ARM.jsonl (resumes)
harder.py score TAG...  -> scores results/harder_TAG.jsonl -> results/harder_scores.json
Questions: 100 LiveCodeBench problems of Jan-Apr 2025 (30 easy, 52 medium, 18 hard) and 140 MMLU-Pro questions (10 per subject), fixed seed."""
import json,os,re,subprocess,sys,tempfile,time; from concurrent.futures import ThreadPoolExecutor,as_completed
from paths import R; Q=json.load(open(R+"data/harder.json",encoding="utf8"))
def prompt(q):
    if q["kind"]=="mmlu": return "Answer this multiple-choice question. Reason briefly step by step, then end with a line of the form: The answer is (X).\n\n"+q["question"].strip()+"\n\n"+"\n".join(f"({chr(65+i)}) {o}" for i,o in enumerate(q["options"]))
    t="Solve this programming problem in Python. "+("Complete the given class." if q["starter"] else "Read from standard input and print to standard output.")+" Reply with the full program in one ```python code block.\n\n"+q["question"]
    return t+("\n\n```python\n"+q["starter"]+"\n```" if q["starter"] else "")
def gen():
    import xmodel as X
    m,arm,np,cps=sys.argv[2],sys.argv[3],int(sys.argv[4]),int(sys.argv[5]); mib=int(sys.argv[6]) if len(sys.argv)>6 else 0; n=int(sys.argv[7]) if len(sys.argv)>7 else 3
    lim=int(os.environ.get("LIMIT","0")); out=f"{R}results/harder_{m}_{arm}{'_try' if lim else ''}.jsonl"; orig=X.command
    def cmd(*a,**k):
        k.pop("ctx",None); c,e,s=orig(*a,ctx=cps*np,**k); c[c.index("-np")+1]=str(np); return c+["--cache-ram","0"]+(["--no-kv-unified"] if np>1 else []),e,s
    X.command=cmd; have=[json.loads(l)["id"] for l in open(out,encoding="utf8")] if os.path.exists(out) else []; todo=[q for q in Q if q["id"] not in have]
    if os.environ.get("RETRY"):   # only the multiple-choice answers that hit the 2048-token limit, again with 4096
        out=out[:-6]+"_retry.jsonl"; base=[json.loads(l) for l in open(f"{R}results/harder_{m}_{arm}.jsonl",encoding="utf8")]; cut={x["id"] for x in base if x["finish"]!="stop"}; have=[json.loads(l)["id"] for l in open(out,encoding="utf8")] if os.path.exists(out) else []
        todo=[q for q in Q if q["id"] in cut and q["kind"]=="mmlu" and q["id"] not in have]
    if lim: todo=todo[::len(todo)//lim][:lim]
    p,_,mib,_=X.start(f"harder_{m}_{arm}",m,arm,mib,n); t=time.time(); k=0
    def one(q):
        c,x=X.ask(prompt(q),max_tokens=4096 if q["kind"]=="lcb" or os.environ.get("RETRY") else 2048,temperature=0); return dict(id=q["id"],text=c["message"]["content"],finish=c["finish_reason"],n=x["predicted_n"],ms=x["predicted_ms"])
    try:
        with ThreadPoolExecutor(np) as ex, open(out,"a",encoding="utf8") as f:
            for r in (z.result() for z in as_completed([ex.submit(one,q) for q in todo])): f.write(json.dumps(r)+"\n"); f.flush(); k+=r["n"]
        print(f"{m} {arm}: {len(todo)} answers, {k} tokens in {time.time()-t:.0f}s = {k/(time.time()-t):.1f} t/s total, streamed {mib:.0f} MiB",flush=True)
    finally: p.kill(); p.wait(); time.sleep(1)
PRE="import sys,math,re,string,random,itertools,functools,collections,heapq,bisect,operator,copy,datetime,decimal,fractions,statistics,time,io\nfrom typing import *\nfrom collections import *\nfrom itertools import *\nfrom functools import *\nfrom heapq import *\nfrom bisect import *\nfrom math import *\nfrom builtins import pow\nsys.setrecursionlimit(50000)\n"
def guard():
    s=open(R+"scripts/humaneval_run.py",encoding="utf8").read(); g=s.split("GUARD='''")[1].split("'''")[0]
    return "import builtins,sys\n_in=builtins.input;_op=builtins.open\n"+g+"builtins.input=_in\nbuiltins.open=lambda f,*a,**k:_op(f,*a,**k) if f==0 else _no()\n"
BAD=re.compile(r'\b(subprocess|shutil|socket|ctypes|winreg|urllib|requests|importlib|pathlib)\b|__import__')
def same(a,b):
    a,b=a.split(),b.split()
    if len(a)!=len(b): return False
    for x,y in zip(a,b):
        if x!=y:
            try:
                if "." not in x+y or abs(float(x)-float(y))>1e-6*max(1,abs(float(y))): return False
            except ValueError: return False
    return True
def lcb(q,text):
    b=re.findall(r"```(?:python3?|py)?\s*\n(.*?)```",text,re.S)
    if not b: return "no code"
    c=max(b,key=len)
    if BAD.search(c): return "blocked"
    with tempfile.TemporaryDirectory() as d:
        s=d+"/s.py"; env={"SYSTEMROOT":os.environ["SYSTEMROOT"],"PYTHONIOENCODING":"utf8"}
        tail="" if not q["func"] else f"\n_f=getattr(Solution(),{q['func']!r}) if 'Solution' in globals() else {q['func']}\nimport json as _j\nfor _l in _T:\n    _a,_e=_l\n    _r=_f(*_a)\n    _r=_j.loads(_j.dumps(_r))\n    if _r!=_e and not(isinstance(_r,float) and abs(_r-_e)<1e-6): print('WRONG'); break\nelse: print('ALLOK')\n"
        head=PRE+("import json as _j0\n_T=_j0.loads(sys.stdin.read())\n" if q["func"] else "")+guard()
        open(s,"w",encoding="utf8").write(head+"\n"+c+"\n"+tail)
        def run(i,to): return subprocess.run([sys.executable,"-I",s],input=i,cwd=d,capture_output=True,text=True,encoding="utf8",errors="replace",timeout=to,env=env)
        err=lambda x:(x.stderr.strip().splitlines() or ["?"])[-1][:90]
        try:
            if q["func"]:
                x=run(json.dumps([[[json.loads(z) for z in t["input"].split("\n")],json.loads(t["output"])] for t in q["tests"]]),60); return "pass" if "ALLOK" in x.stdout else "wrong" if "WRONG" in x.stdout else err(x)
            for t in q["tests"]:
                x=run(t["input"],12)
                if x.returncode: return err(x)
                if not same(x.stdout,t["output"]): return "wrong"
            return "pass"
        except subprocess.TimeoutExpired: return "timeout"
def mmlu(q,text):
    a=re.findall(r"answer is:?\s*\**\s*\(?\$?(?:\\boxed\{)?\(?([A-J])\b",text) or re.findall(r"\(([A-J])\)",text[-200:]); return "no answer" if not a else "pass" if a[-1]==q["answer"] else "wrong"
def score(tags):
    T=json.load(open(R+"data/harder_tests.json",encoding="utf8")); by={q["id"]:dict(q,**T.get(q["id"],{})) for q in Q}; f=R+"results/harder_scores.json"; res=json.load(open(f)) if os.path.exists(f) else {}
    for t in tags:
        rows=[json.loads(l) for l in open(f"{R}results/harder_{t}.jsonl",encoding="utf8")]
        with ThreadPoolExecutor(4) as ex: res[t]=dict(zip([r["id"] for r in rows],ex.map(lambda r:(lcb if by[r["id"]]["kind"]=="lcb" else mmlu)(by[r["id"]],r["text"]),rows)))
        g={}
        for r in rows:
            q=by[r["id"]]
            for k in(q["kind"],*([q["kind"]+" "+q["level"]] if q["kind"]=="lcb" else [])): a=g.setdefault(k,[0,0]); a[0]+=res[t][r["id"]]=="pass"; a[1]+=1
        o={v:sum(x==v for x in res[t].values()) for v in("blocked","timeout","no code","no answer")}
        print(t,{k:f"{a}/{b}" for k,(a,b) in sorted(g.items())},"cut off",sum(r["finish"]!="stop" for r in rows),o,flush=True)
    json.dump(res,open(f,"w"),indent=1)
if __name__=="__main__": gen() if sys.argv[1]=="gen" else score(sys.argv[2:])
