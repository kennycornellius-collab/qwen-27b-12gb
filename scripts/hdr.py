# minimal GGUF header parser (works on truncated files)
import struct,sys,collections,json
F={0:'B',1:'b',2:'H',3:'h',4:'I',5:'i',6:'f',7:'?',10:'Q',11:'q',12:'d'}
from gguf import GGMLQuantizationType as T, GGML_QUANT_SIZES as S
def parse(path):
    f=open(path,'rb'); r=lambda c:struct.unpack('<'+c,f.read(struct.calcsize('<'+c)))[0]
    f.read(4); r('I'); nt=r('Q'); nk=r('Q')
    s=lambda:f.read(r('Q'))
    def v(t):
        if t==8: return s().decode('utf8','replace')
        if t==9:
            et=r('I'); n=r('Q'); return [v(et) for _ in range(n)]
        return r(F[t])
    kv={}
    for _ in range(nk): k=s().decode(); kv[k]=v(r('I'))
    ts=[]
    for _ in range(nt):
        n=s().decode(); d=[r('Q') for _ in range(r('I'))]; t=T(r('I')); o=r('Q')
        e=1
        for x in d: e*=x
        b,z=S[t]; ts.append((n,d,t.name,o,e*z//b))
    al=kv.get('general.alignment',32); return kv,ts,(f.tell()+al-1)//al*al
if __name__=='__main__':
    for p in sys.argv[1:]:
        kv,ts,off=parse(p); c=collections.Counter(); 
        for n,d,t,o,b in ts: c[t]+=b
        print(p,len(ts),'tensors',sum(c.values())//2**20,'MiB data@',off,{k:v//2**20 for k,v in c.most_common()})
        print('  block_count',kv.get('qwen35.block_count'),[ (k,x) for k,x in kv.items() if 'nextn' in k or 'mtp' in k])
        print('  extra:',[(n,t,b//2**20) for n,d,t,o,b in ts if n.startswith('blk.64') or 'nextn' in n])
        print('  blk.0:',sum(b for n,d,t,o,b in ts if n.startswith('blk.0.'))//2**20,'MiB', [(n[6:],t) for n,d,t,o,b in ts if n.startswith('blk.0.') and b>2**20], [(n,t,b//2**20) for n,d,t,o,b in ts if n in('output.weight','token_embd.weight')])
