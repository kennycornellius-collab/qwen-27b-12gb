"""Estimated GPU time per pass spent in weight multiplications, from results/fmt_time.csv. est(type,nbytes,ncols) -> microseconds"""
import csv,sys,collections
from paths import R; A=collections.defaultdict(list)
for r in csv.DictReader(open(R+'results/fmt_time.csv')): A[r['type'].upper(),int(r['cols'])].append(float(r['us'])/float(r['MiB']))
RATE={k:sum(v)/len(v) for k,v in A.items()}
def est(t,nbytes,c): return RATE.get((t,c),RATE['Q4_K',c])*nbytes/2**20
if __name__=='__main__':
    from hdr import parse
    for f in sys.argv[1:]:
        ts=[x for x in parse(R+'models/'+f)[1] if not x[0].startswith('blk.64.') and x[0]!='token_embd.weight' and len(x[1])==2 and x[4]>2**20]
        by=collections.Counter(); sz=collections.Counter()
        for n,d,t,o,b in ts: by[t]+=est(t,b,6)/1000; sz[t]+=b/2**20
        print(f"{f}: {sum(sz.values()):.0f} MiB, decode ms/pass "+" ".join(f"{c} cols {sum(est(t,b,c) for n,d,t,o,b in ts)/1000:.1f};" for c in(1,5,6))); print('   6 cols by type:',{k:(round(v,1),round(sz[k])) for k,v in by.most_common()})
