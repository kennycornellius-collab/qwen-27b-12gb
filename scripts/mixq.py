"""mixq.py raw|sens SAVE_MiB out.gguf -> the Q4 with the cheapest tensors replaced by their GSQ version until SAVE_MiB are saved.
raw: error added per byte saved. sens: the same, weighted by size/err_gsq (an allocation tuned for quality gives sensitive tensors a low error)."""
import sys,json,collections,gguf
mode,save,out=sys.argv[1],float(sys.argv[2])*2**20,sys.argv[3]; from paths import R
E=json.load(open(R+'results/tensor_err.json')); c=[]
for n,v in E.items():
    if n=='token_embd.weight' or n.startswith('blk.64.'): continue        # the embedding table stays in RAM anyway
    s=v['b4']-v['bg']; d=v['gsq']-v['q4']; w=v['bg']/v['gsq'] if mode=='sens' else v['bg']
    if s>=0 and d<=0: c.append((-1,n,s))
    elif s>0: c.append((d*w/s,n,s))
use=set(); got=0; ty=collections.Counter()
for k,n,s in sorted(c):
    if got>=save and k>=0: break
    use.add(n); got+=s; ty[E[n]['t4']+'>'+E[n]['tg']]+=1
print(mode,len(use),'tensors swapped, saved',round(got/2**20),'MiB',ty.most_common(8))
a=gguf.GGUFReader(R+'models/Huihui-Q4-mtpq4.gguf'); g={t.name:t for t in gguf.GGUFReader(R+'models/Huihui-GSQ-IQ3S-mtpq4.gguf').tensors}
w=gguf.GGUFWriter(out,'qwen35')
for k,f in a.fields.items():
    if k.startswith('GGUF.') or k=='general.architecture': continue
    t=f.types[0]; w.add_key_value(k,f.contents(),t,sub_type=f.types[-1] if t==gguf.GGUFValueType.ARRAY else None)
for t in a.tensors:
    t=g[t.name] if t.name in use else t; w.add_tensor(t.name,t.data,raw_dtype=t.tensor_type)
w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()
