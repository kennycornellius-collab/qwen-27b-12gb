"""split3.py model TOTAL_MiB CPU_MiB -> bash lines: OT (host placement) and KEEP (subset computed on the CPU, evenly spaced, CPU-friendly types)."""
import sys
from hdr import parse
from offload_even import pick
def split(model,total,cpu,types=('Q4_K','Q5_K','IQ4_XS')):
    out=pick(model,total); _,ts,_=parse(model); ty={n:t for n,d,t,o,b in ts}; keep=[]; got=seen=0; allb=sum(b for _,b in out); want=cpu*2**20
    for n,b in out:
        seen+=b
        if want and got+b/2<=want*seen/allb and ty[n] in types: keep.append(n); got+=b
    by={}
    for n,_ in out: _b,i,k,_w=n.split('.'); by.setdefault(k,[]).append(i)
    return ",".join(f"blk\\.({'|'.join(v)})\\.{k}\\.weight=CPU" for k,v in by.items()),",".join(keep),allb/2**20,got/2**20,len(keep)
if __name__=='__main__':
    ot,k,a,g,n=split(sys.argv[1],float(sys.argv[2]),float(sys.argv[3])); print(f"OT='{ot}'; export GGML_SCHED_KEEP_CPU='{k}'"); print(f"total {a:.0f} MiB, cpu {g:.0f} MiB in {n}",file=sys.stderr)
