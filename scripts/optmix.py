"""optmix.py MiB_BUDGET LAMBDA_MS METRIC [out.gguf] : pick a version of every tensor that minimises  error + a*size + LAMBDA*decode time,
with a chosen (bisection) so that the weights total MiB_BUDGET. METRIC w|raw. Prints the estimate; writes the file when OUT is given."""
import sys,json,collections
from fmt_model import est
from paths import R; bud,lam,met=float(sys.argv[1]),float(sys.argv[2]),sys.argv[3]; out=sys.argv[4] if len(sys.argv)>4 else None
E=json.load(open(R+'results/tensor_err2.json')); C=6
N={n:o['q4']['bytes'] for n,o in E.items()}; tot=sum(N.values())
# a tensor's error counts in proportion to its share of the weights
def choose(a):
    return {n:min(o,key=lambda k:o[k][met]*N[n]/tot+a*o[k]['bytes']/2**20+lam*est(o[k]['type'],o[k]['bytes'],C)/1000) for n,o in E.items()}
size=lambda c:sum(E[n][k]['bytes'] for n,k in c.items())/2**20
lo,hi=0.0,1e-2
for _ in range(60):
    m=(lo+hi)/2
    if size(choose(m))>bud: lo=m
    else: hi=m
c=choose(hi); t=sum(est(E[n][k]['type'],E[n][k]['bytes'],C) for n,k in c.items())/1000
ty=collections.Counter(E[n][k]['type'] for n,k in c.items()); src=collections.Counter(c.values())
print(f"budget {bud:.0f} lam {lam:g} {met}: {size(c):.0f} MiB, decode {t:.1f} ms, err w {sum(E[n][k]['w']*N[n]/tot for n,k in c.items()):.5f} raw {sum(E[n][k]['raw']*N[n]/tot for n,k in c.items()):.5f}",dict(ty.most_common()),dict(src))
if out:
    import gguf
    F=dict(q4='Huihui-Q4-mtpq4.gguf',gsq='Huihui-GSQ-IQ3S-mtpq4.gguf',**{k:f'src-{k}.gguf' for k in('Q3_K','IQ4_XS','Q4_K')})
    rd={k:{t.name:t for t in gguf.GGUFReader(R+'models/'+F[k]).tensors} for k in set(c.values())|{'q4'}}; a=gguf.GGUFReader(R+'models/'+F['q4'])
    w=gguf.GGUFWriter(out,'qwen35')
    for k,f in a.fields.items():
        if k.startswith('GGUF.') or k=='general.architecture': continue
        ft=f.types[0]; w.add_key_value(k,f.contents(),ft,sub_type=f.types[-1] if ft==gguf.GGUFValueType.ARRAY else None)
    for x in a.tensors:
        x=rd[c[x.name]][x.name] if x.name in c else x; w.add_tensor(x.name,x.data,raw_dtype=x.tensor_type)
    w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close(); print('wrote',out)
