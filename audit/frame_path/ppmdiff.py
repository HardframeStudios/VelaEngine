import sys
def load(p):
    d=open(p,'rb').read()
    # P6\nW H\n255\n
    parts=d.split(b'\n',3)
    return parts[3]
a,b=load(sys.argv[1]),load(sys.argv[2])
n=len(a)//3; diffpx=0; maxd=0; tot=0
for i in range(0,len(a),3):
    d=max(abs(a[i]-b[i]),abs(a[i+1]-b[i+1]),abs(a[i+2]-b[i+2]))
    if d: diffpx+=1; tot+=d; maxd=max(maxd,d)
print(f"{sys.argv[1].split('/')[-1]} vs {sys.argv[2].split('/')[-1]}: differing px {diffpx}/{n} ({100*diffpx/n:.3f}%), max |d| {maxd}, mean|d| over diff {tot/max(diffpx,1):.2f}")
