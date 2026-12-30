import re,subprocess,glob,os
root="."
ren={}
src=[]
for d in ["src","crates/vela-lighting/src","crates/vela-post/src","crates/vela-animation/src","examples"]:
    for p,_,fs in os.walk(d):
        for f in fs:
            if f.endswith(".rs"): src.append(os.path.join(p,f))
def arr(x):
    x=re.sub(r"#\[[^\[\]]*\]","",x)
    while True:
        y=re.sub(r"\[([^\[\];]+);\s*([^\[\]]+)\]",r"<\1;\2>",x)
        if y==x: return y
        x=y
structs={}
for f in src:
    t=re.sub(r"//[^\n]*","",open(f).read())
    for m in re.finditer(r"#\[repr\(C(?:, *align\((\d+)\))?\)\](?:\s*#\[[^\]]*\])*\s*pub struct (\w+)\s*\{([^}]*)\}",t):
        flds=[]
        for fm in re.finditer(r"(?:#\[cfg[^\]]*\]\s*)?pub (\w+)\s*:\s*([^,]+?)\s*(?:,|$)",arr(m.group(3))): flds.append((fm.group(1),fm.group(2)))
        structs[m.group(2)]=(f,flds,int(m.group(1) or 0),"#[cfg" in m.group(3))
SZ={"f32":(4,4),"u32":(4,4),"i32":(4,4),"u64":(8,8),"f64":(8,8),"u8":(1,1),"u16":(2,2),"Vec3":(12,4),"Vec4":(16,16),"Mat4":(64,16),"Vec2":(8,4),"bool":(1,1)}
def size(t):
    t=t.strip()
    while t.startswith("<"):
        inner=t[1:-1]; 
        i=inner.rfind(";"); n=inner[i+1:].strip(); s=size(inner[:i]); 
        if s is None or not n.isdigit(): return None
        return (s[0]*int(n),s[1])
    if t in SZ: return SZ[t]
    if t in structs: return lay(t)[:2]
    return None
def lay(n):
    f,fl,al,_=structs[n]; off=0;A=1;o=[]
    for k,t in fl:
        s=size(t)
        if s is None or s[0] is None: return (None,1,[(k,t,"?")])
        off=(off+s[1]-1)//s[1]*s[1]; o.append((k,off)); off+=s[0];A=max(A,s[1])
    A=max(A,al); return ((off+A-1)//A*A,A,o)
w={}
for line in subprocess.run(["/tmp/vela-audit/backends_full"],env=dict(os.environ,LAYOUTS="1"),capture_output=True,text=True).stdout.split("\n"):
    m=re.match(r"LAYOUT (\S+) (\S*) (\d+) (.*)",line)
    if m: w.setdefault((m.group(2).replace("_atomic",""),int(m.group(3)),m.group(4)),[]).append(m.group(1))
print(len(structs),"repr(C) structs;",len(w),"distinct WGSL structs")
for n in structs:
    s,a,o=lay(n); print("RUST",n,s,structs[n][0],"cfg" if structs[n][3] else "",o)
for (n,s,m),u in sorted(w.items()): print("WGSL",n,s,m[:700],u)
