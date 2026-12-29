"""requant_mtp.py in.gguf out.gguf TYPE -> same file with only the MTP head (blk.64) requantized; every other tensor is copied byte for byte."""
import sys,subprocess,os
import gguf,struct
from hdr import parse
src,dst,ty=sys.argv[1:4]; from paths import R; mini=R+'logs/mini.gguf'; mq=R+'logs/mini_q.gguf'
r=gguf.GGUFReader(src); w=gguf.GGUFWriter(mini,'qwen35')
for k,f in r.fields.items():
    if k.startswith('GGUF.') or k in('general.architecture',): continue
    t=f.types[0]; w.add_key_value(k,f.contents(),t,sub_type=f.types[-1] if t==gguf.GGUFValueType.ARRAY else None)
for t in r.tensors:
    if t.name.startswith('blk.64.'): w.add_tensor(t.name,t.data,raw_dtype=t.tensor_type)
w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()
q=subprocess.run([R+'bin/cu13/llama-quantize.exe','--allow-requantize','--tensor-type',rf'blk\.64\..*={ty}',mini,mq,ty],capture_output=True,text=True)
if q.returncode: print((q.stdout+q.stderr)[-1500:]); sys.exit(1)
new={t.name:t for t in gguf.GGUFReader(mq).tensors}; print({n:t.tensor_type.name for n,t in new.items() if t.n_bytes>2**20}, sum(t.n_bytes for t in new.values())//2**20,'MiB')
w=gguf.GGUFWriter(dst,'qwen35')
for k,f in r.fields.items():
    if k.startswith('GGUF.') or k in('general.architecture',): continue
    t=f.types[0]; w.add_key_value(k,f.contents(),t,sub_type=f.types[-1] if t==gguf.GGUFValueType.ARRAY else None)
for t in r.tensors:
    t=new.get(t.name,t); w.add_tensor(t.name,t.data,raw_dtype=t.tensor_type)
w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close(); os.remove(mini); del new
