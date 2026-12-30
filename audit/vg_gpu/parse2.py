import sys,re,statistics as st
tots=[];per={}
n=0
for l in open(sys.argv[1]):
    if not l.startswith('audit-ts'): continue
    kv={int(k):float(v) for k,v in re.findall(r's(\d+)=([\d.]+)',l)}
    n+=1
    t=sum(v for k,v in kv.items() if 18<=k<=25 or 29<=k<=40)
    tots.append(t)
    for k,v in kv.items():
        per[k]=per.get(k,0)+v
tots=tots[-80:]
srt=sorted(tots)
avg=lambda k: per.get(k,0)/n
print(sys.argv[2].ljust(14), f"shadow ms/frame median {st.median(tots):.2f} p10 {srt[len(srt)//10]:.2f} p90 {srt[9*len(srt)//10]:.2f} | per-frame mean c2 raster {avg(22)+avg(23):.2f} c3 raster {avg(24)+avg(25):.2f} c2 cmp {avg(37):.2f} c3 cmp {avg(40):.2f}")
