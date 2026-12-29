"""setup.py [--jobs N] -> downloads llama.cpp b13758 (official Windows CUDA build + source), applies patches/all-changes.patch, builds the
patched server and puts it in bin/dev. Finished steps are skipped when it runs again."""
import argparse,glob,os,re,shutil,subprocess,sys,urllib.request,zipfile
from paths import R
TAG="b13758"; GH="https://github.com/ggml-org/llama.cpp/"; REL=GH+f"releases/download/{TAG}/"
BINS=[f"llama-{TAG}-bin-win-cuda-13.5-x64.zip","cudart-llama-bin-win-cuda-13.5-x64.zip"]
def fetch(url,name):
    p=R+"downloads/"+name; os.makedirs(R+"downloads",exist_ok=True)
    if os.path.exists(p): return p
    print("Downloading",name,flush=True)
    with urllib.request.urlopen(url) as r,open(p+".part","wb") as f: shutil.copyfileobj(r,f,1<<20)
    want=r.headers.get("Content-Length")
    if want and os.path.getsize(p+".part")!=int(want): sys.exit(f"{name}: the download was cut short, run setup again")
    os.replace(p+".part",p); return p
def unpack(zips,dst):
    """unzip into dst, dropping the single top folder a source archive has; dst only appears once everything is in place"""
    tmp=dst+".tmp"; shutil.rmtree(tmp,ignore_errors=True); os.makedirs(tmp)
    for z in zips: zipfile.ZipFile(z).extractall(tmp)
    top=os.listdir(tmp)
    if len(top)==1 and os.path.isdir(f"{tmp}/{top[0]}"): os.replace(f"{tmp}/{top[0]}",dst); os.rmdir(tmp)
    else: os.replace(tmp,dst)
def patched(patch,root):
    """{file: new text} for a unified diff. Strict: every line must be where the patch says. (git apply can silently skip files inside another repo.)"""
    out={}
    for part in re.split(r"(?m)^diff --git .*\n",patch)[1:]:
        name=re.search(r"(?m)^\+\+\+ b/(.*)$",part)[1]; old=open(root+name,encoding="utf8",newline="").read().replace("\r\n","\n").split("\n"); new=[]; pos=0; todo=[0,0]
        for l in part.split("\n"):
            h=re.match(r"@@ -(\d+)(?:,(\d+))? \+\d+(?:,(\d+))? @@",l) if todo==[0,0] else None
            if h:
                start=int(h[1])-(h[2]!="0"); new+=old[pos:start]; pos=start; todo=[int(h[2] or 1),int(h[3] or 1)]
            elif todo!=[0,0] and l[:1]!="\\":
                if l[:1]!="+":
                    if old[pos]!=l[1:]: sys.exit(f"The patch does not fit {name} line {pos+1}. Is src really {TAG}?")
                    pos+=1; todo[0]-=1
                if l[:1]!="-": new.append(l[1:]); todo[1]-=1
        out[name]="\n".join(new+old[pos:])
    return out
if __name__=="__main__":
    a=argparse.ArgumentParser(); a.add_argument("--jobs",default=""); a=a.parse_args(); os.chdir(R)
    if not os.path.exists("bin/cu13"): os.makedirs("bin",exist_ok=True); unpack([fetch(REL+b,b) for b in BINS],"bin/cu13")
    if not os.path.exists("src/.patched"):
        if os.path.exists("src"): sys.exit("There is a src folder that this script did not finish. Delete it and run setup again.")
        shutil.rmtree("build_full",ignore_errors=True); unpack([fetch(GH+f"archive/refs/tags/{TAG}.zip",f"llama.cpp-{TAG}.zip")],"src")
        new=patched(open("patches/all-changes.patch",encoding="utf8").read(),"src/")
        for n,t in new.items(): open("src/"+n,"w",encoding="utf8",newline="\n").write(t)
        open("src/.patched","w").write(TAG); print("Patched",len(new),"files")
    print("Building (this takes a while the first time)",flush=True)
    if subprocess.run(["cmd","/c",r"scripts\build.bat",a.jobs]).returncode: sys.exit("The build failed.")
    if not os.path.exists("bin/dev"): shutil.copytree("bin/cu13","bin/dev")
    for f in glob.glob("build_full/bin/*.dll")+["build_full/bin/llama-server.exe"]: shutil.copy2(f,"bin/dev")
    print("The patched server is in bin/dev")
