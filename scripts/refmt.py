"""refmt.py out.gguf [LAMBDA] : keep the bit level the Fast Mix gave every tensor, only change the format inside that level.
4-bit and up: the version with the least weighted error + LAMBDA*decode time. Below 4 bits: Q3_K or IQ3_S, same rule."""
import sys,json,collections,gguf
from fmt_model import est; from hdr import parse
from paths import R; out=sys.argv[1]; lam=float(sys.argv[2]) if len(sys.argv)>2 else 2e-4
E=json.load(open(R+'results/tensor_err2.json')); tot=sum(o['q4']['bytes'] for o in E.values()); F4={'IQ4_XS','Q4_K','Q5_K','Q6_K','IQ4_NL'}; F3={'Q3_K','IQ3_S'}
fm={n:(t,b) for n,d,t,o,b in parse(R+'models/Qwen3.8-27B-Fast-Mix.gguf')[1]}; c={}
for n,o in E.items():
    t,b=fm[n]; ok=[k for k,v in o.items() if (v['type'] in F4 and v['bytes']<=b if t in F4 else v['type'] in F3)] or [k for k,v in o.items() if v['type']==t]
    c[n]=min(ok,key=lambda k:o[k]['w']*o['q4']['bytes']/tot+lam*est(o[k]['type'],o[k]['bytes'],6)/1000)
print('MiB %.0f (was %.0f) decode %.1f ms'%(sum(E[n][k]['bytes'] for n,k in c.items())/2**20,sum(fm[n][1] for n in c)/2**20,sum(est(E[n][k]['type'],E[n][k]['bytes'],6) for n,k in c.items())/1000),'err w %.5f'%(sum(E[n][k]['w']*E[n]['q4']['bytes'] for n,k in c.items())/tot),collections.Counter(E[n][k]['type'] for n,k in c.items()),collections.Counter(c.values()))
if out=='-': sys.exit()
SRC=dict(q4='Huihui-Q4-mtpq4.gguf',gsq='Huihui-GSQ-IQ3S-mtpq4.gguf',**{k:f'src-{k}.gguf' for k in('Q3_K','IQ4_XS','Q4_K')})
rd={k:{t.name:t for t in gguf.GGUFReader(R+'models/'+f).tensors} for k,f in SRC.items()}; a=gguf.GGUFReader(R+'models/'+SRC['q4']); w=gguf.GGUFWriter(out,'qwen35')
for k,f in a.fields.items():
    if k.startswith('GGUF.') or k=='general.architecture': continue
    ft=f.types[0]; w.add_key_value(k,f.contents(),ft,sub_type=f.types[-1] if ft==gguf.GGUFValueType.ARRAY else None)
for x in a.tensors:
    x=rd[c[x.name]][x.name] if x.name in c else x; w.add_tensor(x.name,x.data,raw_dtype=x.tensor_type)
w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()
