"""Relative squared error of each quantized tensor in the Q4 and the GSQ file against the Q6_K, on a sample of rows -> results/tensor_err.json"""
import sys,json,numpy as np; from concurrent.futures import ThreadPoolExecutor
from paths import R; sys.path.insert(0,R+'src/gguf-py')
from gguf import GGUFReader; from gguf.quants import dequantize
M=R+'models/'; rd={k:{t.name:t for t in GGUFReader(M+f).tensors} for k,f in dict(q4='Huihui-Q4-mtpq4.gguf',gsq='Huihui-GSQ-IQ3S-mtpq4.gguf',q6='Huihui-Qwen3.8-27B-abliterated-Q6_K.gguf').items()}
def one(n):
    a={k:v[n] for k,v in rd.items()}
    if len(a['q6'].shape)!=2 or a['q4'].n_bytes<2**20: return
    if len({t.data.shape[0] for t in a.values()})!=1: print('skip',n,[(k,t.data.shape,t.tensor_type.name,list(t.shape)) for k,t in a.items()]); return
    r=a['q6'].data.shape[0]; ix=np.linspace(0,r-1,24).astype(int)
    x={k:dequantize(np.array(t.data[ix]),t.tensor_type).astype(np.float32) for k,t in a.items()}
    e=float((x['q6']**2).sum()); return n,dict(q4=float(((x['q4']-x['q6'])**2).sum())/e,gsq=float(((x['gsq']-x['q6'])**2).sum())/e,b4=int(a['q4'].n_bytes),bg=int(a['gsq'].n_bytes),t4=a['q4'].tensor_type.name,tg=a['gsq'].tensor_type.name)
with ThreadPoolExecutor(6) as p: o=dict(x for x in p.map(one,rd['q4']) if x)
json.dump(o,open(R+'results/tensor_err.json','w'))
import collections; g=collections.defaultdict(list)
for v in o.values(): g['q4',v['t4']].append(v['q4']); g['gsq',v['tg']].append(v['gsq'])
for k,v in sorted(g.items()): print(k,len(v),f'mean rel err {np.mean(v):.4f}')
print('gsq smaller-or-equal AND more accurate:',sum(v['bg']<=v['b4'] and v['gsq']<v['q4'] for v in o.values()),'of',len(o))
