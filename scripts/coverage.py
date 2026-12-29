import json,glob
from paths import R
from tokenizers import Tokenizer
t=Tokenizer.from_file(R+'models/tokenizer.json'); t=t if hasattr(t,'encode') else t.compile(); D={}
seen=set(); g=[]
for l in open(R+'results/runs.jsonl',encoding='utf8'):
    r=json.loads(l)
    for k in('code','prose','long'):
        if r[k]['sha'] not in seen: seen.add(r[k]['sha']); D.setdefault('out_'+k,[]).append(r[k]['text'])
D={k:'\n'.join(v) for k,v in D.items()}
D['cpp_source']=open(R+'src/common/speculative.cpp',encoding='utf8').read()
D['readme_docs']=''.join(open(f,encoding='utf8').read() for f in glob.glob(R+'src/docs/*.md'))
Ks=[8192,16384,32768,49152,65536,98304,131072]
print('K:',Ks)
for k,s in D.items():
    ids=t.encode(s).ids; print(f'{k:12} n={len(ids):6}',*(f'{sum(i<K for i in ids)/len(ids)*100:6.1f}' for K in Ks))
