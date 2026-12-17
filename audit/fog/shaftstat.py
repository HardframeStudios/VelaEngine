import sys
def load(p):
    d=open(p,'rb').read();parts=[];i=0
    while len(parts)<4:
        while d[i:i+1].isspace(): i+=1
        j=i
        while not d[j:j+1].isspace(): j+=1
        parts.append(d[i:j]); i=j
    i+=1; w,h=int(parts[1]),int(parts[2]); return w,h,d[i:i+w*h*3]
lut=[]
for c in range(256):
    s=c/255.0; lut.append(s/12.92 if s<=0.04045 else ((s+0.055)/1.055)**2.4)
for p in sys.argv[1:]:
    w,h,px=load(p)
    y0,y1=int(h*0.30),int(h*0.95)
    lum=[]; grad=0.0; n=0
    for y in range(y0,y1):
        prev=None
        for x in range(w):
            k=(y*w+x)*3
            L=0.2126*lut[px[k]]+0.7152*lut[px[k+1]]+0.0722*lut[px[k+2]]
            lum.append(L)
            if prev is not None: grad+=abs(L-prev); n+=1
            prev=L
    s=sorted(lum); q=lambda f: s[int(f*(len(s)-1))]
    mean=sum(lum)/len(lum); var=sum((v-mean)**2 for v in lum)/len(lum)
    print(f"{p.split('/')[-1]}: rows30-95% mean={mean:.4f} p10={q(0.1):.4f} p50={q(0.5):.4f} p90={q(0.9):.4f} p90/p10={q(0.9)/max(q(0.1),1e-6):.3f} std={var**0.5:.4f} mean|dx|={grad/n:.5f}")
