import json,subprocess,os,re
root="/tmp/vela-audit/mut"; muts=json.load(open("/tmp/vela-audit/muts.json")); env=dict(os.environ,RUSTC_WRAPPER="sccache")
cmds={"garden":"--headless --frozen --frames 6 --scale 0 --no-hud --output","terrain":"--headless --size 400 --frames 4 --whole --no-hud --output","terrainf":"--headless --size 400 --frames 4 --flat-clusters --no-hud --output","volumetrics":"--headless --output","shaders":"--headless --frozen --output","atom":"--headless --atoms 64 --frozen --frames 2 --output"}
def build():
    r=subprocess.run(["cargo","build","--release","-j","6"]+sum([["--example",e] for e in ["garden","terrain","volumetrics","shaders","atom"]],[]),cwd=root,env=env,capture_output=True,text=True)
    return r.returncode
def shot(tag):
    o={}
    for k,a in cmds.items():
        p=f"/tmp/vela-audit/eq_{k}.ppm"
        try: os.remove(p)
        except OSError: pass
        try: subprocess.run([f"{root}/target/release/examples/{k.rstrip('f') if k=='terrainf' else k}"]+a.split()+[p],capture_output=True,timeout=90,cwd=root)
        except subprocess.TimeoutExpired: pass
        o[k]=open(p,"rb").read() if os.path.exists(p) else b""
    return o
def diff(a,b):
    if len(a)!=len(b) or not a: return "n/a"
    n=sum(x!=y for x,y in zip(a,b)); m=max((abs(x-y) for x,y in zip(a,b)),default=0)
    return f"{100*n/len(a):.2f}%/max{m}"
print("build",build()); A=shot("a"); B=shot("b"); print("base vs base",{k:diff(A[k],B[k]) for k in A},flush=True)
for i in [0,1,2,3,4,5,6,7,8,9,10,11,14,15,17,18,19,20,22,23,24,27]:
    f,l,a,b=muts[i]; p=f"{root}/{f}"; src=open(p).read(); L=src.split("\n"); L[l-1]=L[l-1].replace(a,b,1); open(p,"w").write("\n".join(L))
    rc=build(); C=shot("c"); open(p,"w").write(src)
    print(i,f.split("/")[-1]+":"+str(l),rc,{k:diff(A[k],C[k]) for k in A if A[k]!=C[k]},flush=True)
print("DONE")
