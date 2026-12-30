"""humaneval_run.py NAME... -> executes the generated solutions against the HumanEval tests. Each runs in its own isolated process, in an empty
temp folder, with a timeout and with file/process/network functions removed; code that imports such modules is not run and is reported."""
import gzip,json,re,subprocess,sys,tempfile,os; from concurrent.futures import ThreadPoolExecutor
from paths import R; P={(d:=json.loads(l))['task_id']:d for l in gzip.open(R+'data/HumanEval.jsonl.gz','rt',encoding='utf8')}
GUARD='''import builtins,os,shutil,subprocess,socket,sys
def _no(*a,**k): raise PermissionError("blocked")
for m,ns in((os,"system remove unlink rmdir removedirs rename replace kill putenv chdir mkdir makedirs startfile popen spawnv execv truncate chmod link symlink open".split()),(shutil,"rmtree move copyfile chown".split()),(subprocess,"Popen run call check_output".split()),(socket,["socket"])):
    for n in ns:
        if hasattr(m,n): setattr(m,n,_no)
builtins.open=_no; builtins.input=_no; builtins.exit=builtins.quit=_no
for m in("ctypes","_ctypes","winreg","msvcrt"): sys.modules[m]=None
'''
BAD=re.compile(r'\b(subprocess|shutil|socket|ctypes|winreg|urllib|requests|importlib|pathlib)\b|\bimport\s+os\b|\bfrom\s+os\b|__import__')
def code(q,t):
    b=re.findall(r'```(?:python|py)?\s*\n(.*?)```',t,re.S); c=max(b,key=len) if b else re.sub(r'^```.*$','',t,flags=re.M)
    pre=q['prompt'].split('def ')[0] if q['prompt'].count('\ndef ')<2 else q['prompt']+'    pass\n'   # keep imports and helper functions of the prompt
    return pre+'\n'+c
def one(r):
    q=P[r['task_id']]; c=code(q,r['text'])
    if BAD.search(c): return r['task_id'],'blocked'
    with tempfile.TemporaryDirectory() as d:
        try: x=subprocess.run([sys.executable,'-I','-c',f"{GUARD}\n{c}\n{q['test']}\ncheck({q['entry_point']})\nprint('ALLOK')"],cwd=d,capture_output=True,text=True,timeout=20,env={'SYSTEMROOT':os.environ['SYSTEMROOT']})
        except subprocess.TimeoutExpired: return r['task_id'],'timeout'
        return r['task_id'],'pass' if 'ALLOK' in x.stdout else (x.stderr.strip().splitlines() or ['?'])[-1][:90]
res={}
if 'canonical' in sys.argv: open(R+'results/humaneval_canonical.jsonl','w').write('\n'.join(json.dumps(dict(task_id=k,text='```python\n'+q['prompt']+q['canonical_solution']+'\n```',finish='stop',n=0,ms=1)) for k,q in P.items()))
for n in sys.argv[1:]:
    rows=[json.loads(l) for l in open(f'{R}results/humaneval_{n}.jsonl',encoding='utf8') if l.strip()]
    with ThreadPoolExecutor(5) as p: res[n]=dict(p.map(one,rows))
    ok=sum(v=='pass' for v in res[n].values()); t=sum(r['n'] for r in rows); ms=sum(r['ms'] for r in rows)
    print(f"{n}: {ok}/{len(rows)} = {100*ok/len(rows):.1f}%  {t/ms*1000:.1f} t/s, cut off {sum(r['finish']!='stop' for r in rows)}"); print('   fails:',{k.split('/')[1]:v for k,v in res[n].items() if v!='pass'})
json.dump(res,open(R+os.environ.get('SCORES','results/humaneval_scores.json'),'w'),indent=1)
