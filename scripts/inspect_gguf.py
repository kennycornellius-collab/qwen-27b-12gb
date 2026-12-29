import sys,collections
from gguf import GGUFReader
r=GGUFReader(sys.argv[1])
for k,f in r.fields.items():
    if k.startswith('tokenizer') and 'template' not in k and 'model' not in k and 'pre' not in k: continue
    try: v=f.contents()
    except Exception as e: v=repr(e)
    print(k,'=',str(v)[:160].replace('\n',' '))
c=collections.defaultdict(lambda:[0,0])
for t in r.tensors:
    c[t.tensor_type.name][0]+=1; c[t.tensor_type.name][1]+=int(t.n_bytes)
print({k:(n,round(b/2**20)) for k,(n,b) in c.items()}, 'total MiB',sum(b for n,b in c.values())//2**20)
for t in r.tensors:
    if t.name.startswith(('blk.0.','blk.3.','token','output','mtp','blk.64','blk.63.')) or 'mtp' in t.name or 'nextn' in t.name: print(t.name,list(map(int,t.shape)),t.tensor_type.name,round(int(t.n_bytes)/2**20,1))
