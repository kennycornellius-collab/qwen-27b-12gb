"""klx.py REF.gguf TEST.gguf... -> KL divergence of each TEST against REF on logs/kl_text.txt (16 x 1024 tokens, as in REPORT.md; not included, use any plain text of about 120 KB), official build.
The reference logits go to a temporary file that is deleted at the end."""
import os,re,subprocess,sys,json
from paths import R; B=R+"logs/klx_base.bin"; ref,tests=sys.argv[1],sys.argv[2:]
def run(m,log,*a):
    with open(R+f"logs/klx_{log}.log","w",encoding="utf8",errors="replace") as f: rc=subprocess.run([R+"bin/cu13/llama-perplexity.exe","-m",m,"-c","1024","-b","1024","-ub","512","--chunks","16","-fa","on",*a],cwd=R,stdout=f,stderr=subprocess.STDOUT).returncode
    t=open(R+f"logs/klx_{log}.log",encoding="utf8").read(); assert rc==0,(rc,t[-600:]); return t
nm=lambda p:os.path.basename(p)[:-5]
try:
    t=run(ref,"base_"+nm(ref),"-f","logs/kl_text.txt","--save-all-logits",B); e=re.search(r"Final estimate: PPL = ([\d.]+)",t); assert e,"reference incomplete"; print(f"{nm(ref)}: reference, PPL {e[1]}",flush=True)
    for m in tests:
        t=run(m,nm(m),"--kl-divergence-base",B,"--kl-divergence")
        g=lambda p:(re.search(p,t) or [None,"?"])[1]
        o=dict(ref=nm(ref),model=nm(m),kl=g(r"Mean\s+KLD:\s+([\d.]+)"),kl99=g(r"99\.0%\s+KLD:\s+([\d.]+)"),top1=g(r"Same top p:\s+([\d.]+)"),ppl=g(r"Mean PPL\(Q\)\s*:\s*([\d.]+)"),ppl_ref=e[1]); print(o,flush=True); open(R+"results/klx.jsonl","a").write(json.dumps(o)+"\n")
finally:
    if os.path.exists(B): os.remove(B)
