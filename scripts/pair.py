"""pair.py model TOTAL_MiB N_CPU -> in N evenly spaced layers: ffn_up on the CPU, ffn_gate streamed (they run in parallel); the rest of TOTAL is streamed evenly."""
import sys
from hdr import parse
def pair(model,total,n,maxb=None):
    _,ts,_=parse(model); sz={a:b for a,d,t,o,b in ts}; nm=lambda i,k:f'blk.{i}.{k}.weight'
    cpu=[int((j+.5)*64/n) for j in range(n)] if n else []
    host={nm(i,k) for i in cpu for k in('ffn_up','ffn_gate')}; left=total*2**20-sum(sz[x] for x in host)
    cand=[nm(i,k) for i in range(64) for k in('ffn_gate','ffn_up','ffn_down') if nm(i,k) not in host and (not maxb or sz[nm(i,k)]<=maxb*2**20)]
    step=sum(sz[c] for c in cand)/left; seen=taken=0
    for c in cand:
        seen+=sz[c]
        if taken+sz[c]/2<=seen/step: host.add(c); taken+=sz[c]
    by={}
    for i in range(64):
        for k in('ffn_gate','ffn_up','ffn_down'):
            if nm(i,k) in host: by.setdefault(k,[]).append(i)
    keep=[nm(i,'ffn_up') for i in cpu]
    return ",".join(f"blk\\.({'|'.join(map(str,v))})\\.{k}\\.weight=CPU" for k,v in by.items()),",".join(keep),sum(sz[h] for h in host)/2**20,sum(sz[k] for k in keep)/2**20,max(sz[h] for h in host)/2**20
if __name__=='__main__':
    a=pair(sys.argv[1],float(sys.argv[2]),int(sys.argv[3]),float(sys.argv[4]) if len(sys.argv)>4 else None)
    print(f"OT='{a[0]}'; export GGML_SCHED_KEEP_CPU='{a[1]}'"); print(f"host {a[2]:.0f} MiB, cpu {a[3]:.0f}, largest tensor {a[4]:.0f}",file=sys.stderr)
