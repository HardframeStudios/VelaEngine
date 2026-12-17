import sys
def load(p):
    d=open(p,'rb').read()
    # parse header
    parts=[];i=0
    while len(parts)<4:
        while d[i:i+1].isspace(): i+=1
        if d[i:i+1]==b'#':
            while d[i:i+1]!=b'\n': i+=1
            continue
        j=i
        while not d[j:j+1].isspace(): j+=1
        parts.append(d[i:j]); i=j
    i+=1
    w,h=int(parts[1]),int(parts[2])
    return w,h,d[i:i+w*h*3]
for p in sys.argv[1:]:
    w,h,px=load(p)
    n=w*h
    def lin(c):
        s=c/255.0
        return s/12.92 if s<=0.04045 else ((s+0.055)/1.055)**2.4
    lut=[lin(c) for c in range(256)]
    tot=0.0; sat=0; m8=0
    for k in range(0,len(px),3):
        r,g,b=px[k],px[k+1],px[k+2]
        tot+=0.2126*lut[r]+0.7152*lut[g]+0.0722*lut[b]
        m8+= (r+g+b)/3
        if r>=250 and g>=250 and b>=250: sat+=1
    print(f"{p}: {w}x{h} meanLinLum={tot/n:.4f} mean8={m8/n:.1f} white%={100*sat/n:.2f}")
