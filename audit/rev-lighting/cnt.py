import sys
def rd(p):
    b=open(p,'rb').read(); q=b.split(b'\n',3); w,h=map(int,q[1].split()); return w,h,q[3]
w,h,a=rd(sys.argv[1]); _,_,b=rd(sys.argv[2])
bad=[i//3 for i in range(0,len(a),3) if max(abs(a[i+k]-b[i+k]) for k in range(3))>6]
print(len(bad), w*h, [ (i%w,i//w) for i in bad[:8]], (min(i%w for i in bad),max(i%w for i in bad),min(i//w for i in bad),max(i//w for i in bad)) if bad else None)
