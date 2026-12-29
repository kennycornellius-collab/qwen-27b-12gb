"""offload_even.py model MiB -> -ot argument choosing individual large tensors spaced evenly in execution order (best for overlapped streaming)."""
import sys
from hdr import parse
def pick(model,mib,kinds=('ffn_gate','ffn_up','ffn_down')):
    _,ts,_=parse(model); sz={n:b for n,d,t,o,b in ts}
    seq=[(f'blk.{i}.{k}.weight',sz[f'blk.{i}.{k}.weight']) for i in range(64) for k in kinds]
    tot=sum(b for _,b in seq); step=tot/(mib*2**20); out=[]; acc=step/2; need=mib*2**20
    # error-diffusion: walk the tensors and take one whenever the taken share lags the target share
    seen=taken=0
    for n,b in seq:
        seen+=b
        if taken+b/2<=seen/step: out.append((n,b)); taken+=b
    return out
if __name__=='__main__':
    o=pick(sys.argv[1],float(sys.argv[2]))
    by={}
    for n,_ in o: _,i,k,_w=n.split('.'); by.setdefault(k,[]).append(i)
    print(",".join(f"blk\\.({'|'.join(v)})\\.{k}\\.weight=CPU" for k,v in by.items()))
    print(len(o),'tensors',round(sum(b for _,b in o)/2**20),'MiB',file=sys.stderr)
