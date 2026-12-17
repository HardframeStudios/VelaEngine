import sys
def load(p):
    d=open(p,'rb').read();parts=[];i=0
    while len(parts)<4:
        while d[i:i+1].isspace(): i+=1
        j=i
        while not d[j:j+1].isspace(): j+=1
        parts.append(d[i:j]); i=j
    i+=1; w,h=int(parts[1]),int(parts[2]); return w,h,d[i:i+w*h*3]
def mean(px,w,x0,y0,x1,y1):
    s=0;n=0
    for y in range(y0,y1):
        for x in range(x0,x1):
            k=(y*w+x)*3; s+=(px[k]+px[k+1]+px[k+2])/3; n+=1
    return s/n
for p in sys.argv[1:]:
    w,h,px=load(p); bw,bh=w//8,h//8
    r={'TL':(0,0),'TR':(w-bw,0),'BL':(0,h-bh),'BR':(w-bw,h-bh),'top-centre':(w//2-bw//2,0),'centre':(w//2-bw//2,h//2-bh//2),'mid-left':(0,h//2-bh//2)}
    print(p.split('/')[-1]+": "+"  ".join(f"{k}={mean(px,w,x,y,x+bw,y+bh):.1f}" for k,(x,y) in r.items()))
