import json,subprocess,os,re,sys,time
root="/tmp/vela-audit/mut"; muts=json.load(open("/tmp/vela-audit/muts.json")); out=open("/tmp/vela-audit/mut_results.txt","a")
env=dict(os.environ,RUSTC_WRAPPER="sccache")
for k,(f,l,a,b) in enumerate(muts):
    p=f"{root}/{f}"; src=open(p).read(); lines=src.split("\n")
    i=(l-1) if l else next((i for i,x in enumerate(lines) if a in x),-1)
    if i<0 or a not in lines[i]: out.write(f"{k} SKIP {f}:{l}\n"); continue
    lines[i]=lines[i].replace(a,b,1); open(p,"w").write("\n".join(lines)); t=time.time()
    try:
        r=subprocess.run(["cargo","test","--release","-j","6","--workspace","--exclude","vela-audit-shader","--no-fail-fast"],cwd=root,env=env,capture_output=True,text=True,timeout=600)
        txt=r.stdout+r.stderr
        fails=sorted(set(re.findall(r"^test (\S+) \.\.\. FAILED",txt,re.M)))
        st="KILLED" if fails else ("BUILD" if r.returncode else "SURVIVED")
        extra=fails if fails else ("" if st!="BUILD" else txt[-400:].replace("\n"," | "))
    except subprocess.TimeoutExpired: st,extra="TIMEOUT",""
    open(p,"w").write(src)
    out.write(f"{k} {st} {f}:{i+1} [{a} -> {b}] {extra} {time.time()-t:.0f}s\n"); out.flush()
out.write("DONE\n"); out.close()
