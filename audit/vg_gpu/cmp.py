import numpy as np, sys
S=4096
def load(n): return np.fromfile(f'{sys.argv[1]}/dump_{n}.f32',dtype=np.float32).reshape(4,S,S)
A=load('A')
def edge_free(occ):
    # texels whose 3x3 neighbourhood has uniform occupancy (not within 1 texel of a silhouette edge)
    p=np.pad(occ,1,mode='edge'); u=np.ones_like(occ,dtype=bool)
    for dy in (0,1,2):
        for dx in (0,1,2):
            u &= p[dy:dy+S,dx:dx+S]==occ
    return u
for n in ['B','D','E']:
    X=load(n)
    for c in range(4):
        a=A[c]; x=X[c]
        oa=a>0; ox=x>0
        mis=oa!=ox
        far=mis & edge_free(oa)
        both=oa&ox
        d=np.abs(a[both]-x[both])
        q=np.quantile(d,[0.5,0.99]) if d.size else [0,0]
        print(f"{n} c{c}: covered A {oa.mean()*100:6.2f}%  occupancy mismatch {mis.mean()*100:6.3f}%  of which >1 texel from an A edge {far.mean()*100:6.3f}%  |dz| on common texels p50 {q[0]:.2e} p99 {q[1]:.2e}  frac |dz|>1e-3 {(d>1e-3).mean()*100 if d.size else 0:.3f}%")
