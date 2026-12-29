"""launch.py turbo|fast|q4|q3 [--think] [--ctx N] [--port N] [--margin MiB]  -> starts the tuned server. Streams just enough of the model from RAM to fit the VRAM that is free right now."""
import argparse,json,os,subprocess,sys,time,urllib.request
from paths import ROOT
from pair import pair
a=argparse.ArgumentParser(); a.add_argument("model",choices=["turbo","fast","q4","q3"]); a.add_argument("--think",action="store_true")
a.add_argument("--ctx",type=int,default=8192); a.add_argument("--port",type=int,default=8080); a.add_argument("--margin",type=int,default=0); a=a.parse_args()
def run(c): return subprocess.run(c,capture_output=True,text=True).stdout
# file, MiB streamed from RAM with the desktop using 309 MiB (negative = room to spare), tokens drafted per pass
name,base,n={"turbo":("Qwen3.8-27B-Turbo-Mix.gguf",1180,5),"fast":("Qwen3.8-27B-Fast-Mix.gguf",1180,5),"q4":("Huihui-Q4-mtpq4.gguf",2280,5),"q3":("Huihui-Qwen3.8-27B-abliterated-GSQ-RCO-IQ3_XXS-mtp.gguf",-1000,4)}[a.model]
m=ROOT+"/models/"+name; exe=ROOT+"/bin/dev/llama-server.exe"
if not os.path.exists(exe): sys.exit("The engine is not built yet. Run setup.bat first.")
if not os.path.exists(m): sys.exit(f"Missing model file: models/{name}\nThe README explains how to get it.")
def ollama(path,body=None): return json.load(urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:11434/api/"+path,body and json.dumps(body).encode(),{"Content-Type":"application/json"}),timeout=10))
try:      # over HTTP, because the "ollama" command starts Ollama when it is not running and then never returns
    for x in ollama("ps")["models"]: print("Unloading Ollama model to free VRAM:",x["name"]); ollama("generate",dict(model=x["name"],keep_alive=0,stream=False)); time.sleep(2)
except OSError: pass
used=int(run(["nvidia-smi","--query-gpu=memory.used","--format=csv,noheader,nounits"]).split()[0])
extra=max(0,used-309)+max(0,(a.ctx-8192)*36//1024)+a.margin      # tuned with 309 MiB used by the desktop; ~36 KiB of KV per token
stream=base+extra
spec=["--spec-type","draft-mtp","--spec-draft-n-max",str(n)]
ot=["-ot",pair(m,stream,0,52)[0]] if stream>0 else []
print(f"VRAM in use by other apps: {used} MiB -> streaming {max(0,stream)} MiB of weights from RAM each pass\nAPI: http://127.0.0.1:{a.port}  (OpenAI style: /v1)\nClose this window to stop the server.\n",flush=True)
env=dict(os.environ,GGML_OP_OFFLOAD_MIN_BATCH="1",GGML_SCHED_STREAM_SLOTS="2",LLAMA_MTP_HEAD_K="98304")
cmd=[exe,"-m",m,"-a","qwen3.8-27b-"+a.model,"--host","127.0.0.1","--port",str(a.port),"-np","1","-c",str(a.ctx),"-fa","on","-ctk","q8_0","-ctv","q8_0",
 "-ngl","99","-fit","off","-lm","none","-b","512","-ub","256","--spec-draft-sampling","probabilistic","--cache-ram","1024","--ctx-checkpoints","6",
 "--reasoning","on" if a.think else "off","--temp","0.9","--top-p","1","--min-p","0.05",*spec,*ot]
p=subprocess.Popen(cmd,env=env)
try: sys.exit(p.wait())
except KeyboardInterrupt: p.kill()
