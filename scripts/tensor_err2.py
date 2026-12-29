"""Error of every candidate version of every weight tensor against the Q6_K, weighted by the importance matrix -> results/tensor_err2.json
relative error = sum_j w_j (q_ij - x_ij)^2 / sum_j w_j x_ij^2 on sampled rows; also the unweighted one"""
import sys,json,numpy as np,os,collections; from concurrent.futures import ThreadPoolExecutor
from paths import R; sys.path.insert(0,R+'src/gguf-py')
from gguf import GGUFReader; from gguf.quants import dequantize
F=dict(q6='Huihui-Qwen3.8-27B-abliterated-Q6_K.gguf',q4='Huihui-Q4-mtpq4.gguf',gsq='Huihui-GSQ-IQ3S-mtpq4.gguf',**{k:f'src-{k}.gguf' for k in('Q3_K','IQ4_XS','Q4_K','Q5_K') if os.path.exists(R+f'models/src-{k}.gguf')})
rd={k:{t.name:t for t in GGUFReader(R+'models/'+f).tensors} for k,f in F.items()}
im={}; I={t.name:t for t in GGUFReader(R+'results/imatrix.gguf').tensors}
for n,t in I.items():
    if n.endswith('.in_sum2'): im[n[:-8]]=np.array(t.data).reshape(-1).astype(np.float64)
def one(n):
    a={k:v[n] for k,v in rd.items() if n in v}
    if n.startswith('blk.64.') or n=='token_embd.weight' or len(a['q6'].shape)!=2 or a['q4'].n_bytes<2**20: return
    r=a['q6'].data.shape[0]; ix=np.linspace(0,r-1,32).astype(int); w=im.get(n)
    x=dequantize(np.array(a['q6'].data[ix]),a['q6'].tensor_type).astype(np.float64); w=np.ones(x.shape[1]) if w is None or w.size!=x.shape[1] else w/w.mean()
    o={}
    for k,t in a.items():
        if k=='q6': continue
        d=(dequantize(np.array(t.data.reshape(r,-1)[ix]),t.tensor_type).astype(np.float64)-x)**2
        o[k]=dict(type=t.tensor_type.name,bytes=int(t.n_bytes),w=float((d*w).sum()/(x*x*w).sum()),raw=float(d.sum()/(x*x).sum()))
    return n,o,n in im
with ThreadPoolExecutor(6) as p: z=[y for y in p.map(one,rd['q6']) if y]
json.dump({n:o for n,o,_ in z},open(R+'results/tensor_err2.json','w')); print(len(z),'tensors, with importance:',sum(i for *_,i in z))
g=collections.defaultdict(list)
for _,o,_ in z:
    for k,v in o.items(): g[k,v['type']].append((v['w'],v['raw']))
for k,v in sorted(g.items()): print(k,len(v),'weighted %.4f raw %.4f'%tuple(np.mean(v,0)))
