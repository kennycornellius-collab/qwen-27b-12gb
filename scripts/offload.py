"""offload.py model MiB [pattern] -> prints an -ot argument moving ~MiB of FFN tensors (whole FFN blocks, evenly spaced) out of VRAM."""
import sys
from hdr import parse
def pick(model,mib,buf='CPU',kinds=('ffn_down','ffn_gate','ffn_up')):
    _,ts,_=parse(model); g={}
    for n,d,t,o,b in ts:
        p=n.split('.')
        if p[0]=='blk' and int(p[1])<64 and p[2] in kinds: g[int(p[1])]=g.get(int(p[1]),0)+b
    ids=sorted(g); avg=sum(g.values())/len(g)/2**20; k=min(len(ids),max(1,round(mib/avg)))
    ch=sorted({ids[int((i+.5)*len(ids)/k)] for i in range(k)})
    return "blk\\.("+"|".join(map(str,ch))+")\\.("+"|".join(kinds)+")\\.weight="+buf, sum(g[i] for i in ch)/2**20
if __name__=='__main__':
    a,s=pick(sys.argv[1],float(sys.argv[2]),*(sys.argv[3:4])); print(a); print(round(s),'MiB',file=sys.stderr)
