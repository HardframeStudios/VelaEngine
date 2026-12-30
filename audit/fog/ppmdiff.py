import sys
sys.path.insert(0,'.')
def load(p):
    d=open(p,'rb').read();parts=[];i=0
    while len(parts)<4:
        while d[i:i+1].isspace(): i+=1
        j=i
        while not d[j:j+1].isspace(): j+=1
        parts.append(d[i:j]); i=j
    i+=1; w,h=int(parts[1]),int(parts[2]); return w,h,d[i:i+w*h*3]
a=load(sys.argv[1]); b=load(sys.argv[2]); bands=int(sys.argv[3]) if len(sys.argv)>3 else 4
w,h,pa=a; _,_,pb=b
tot=0; per=[0]*bands; cnt=[0]*bands; mx=0
for y in range(h):
    bi=y*bands//h; row=y*w*3
    s=0
    for k in range(row,row+w*3):
        dd=abs(pa[k]-pb[k]); s+=dd
        if dd>mx: mx=dd
    per[bi]+=s; cnt[bi]+=w*3; tot+=s
print(f"{sys.argv[1].split('/')[-1]} vs {sys.argv[2].split('/')[-1]}: MAD={tot/(w*h*3):.3f} max={mx} bands(top->bottom)="+" ".join(f"{per[i]/cnt[i]:.2f}" for i in range(bands)))
