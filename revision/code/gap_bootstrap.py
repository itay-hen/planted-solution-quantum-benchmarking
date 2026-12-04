"""Table IV: medians of Delta_exc with bootstrap 95% intervals, from data/gap_scan.jsonl.
Output: ../data/tab_gapci.tex and ../data/tab_gapci.json"""
import json,sys,os
import numpy as np
from collections import defaultdict
D=os.path.join(os.path.dirname(os.path.abspath(__file__)),"..","data")
OUT=os.path.join(D,"tab_gapci.tex")
rows=[json.loads(l) for l in open(os.path.join(D,"gap_scan.jsonl"))]
by=defaultdict(list)
for r in rows: by[(r["scheme"],r["n"],r["c"])].append(r)
ns=sorted({r["n"] for r in rows}); cs=sorted({r["c"] for r in rows})
print("flags:",sum(r["flag_kernel_larger_than_predicted"] for r in rows))
# pooled unique fractions
for s in ("bimodal","golf_course"):
    print(s,"pooled frac:",[ (c, round(np.mean([r["struct_dim"]==1 for n in ns for r in by[(s,n,c)]]),4)) for c in cs])
    print(s,"kept frac c=0 by n:",[ (n, round(np.mean([r["struct_dim"]==1 for r in by[(s,n,0)]]),2)) for n in ns])
# bootstrap CIs of medians
rng=np.random.default_rng(20261124); B=20000
res={}
for s in ("bimodal","golf_course"):
    for n in ns:
        for c in cs:
            g=np.array([r["gap_exc"] for r in by[(s,n,c)] if r["struct_dim"]==1])
            idx=rng.integers(0,len(g),size=(B,len(g)))
            meds=np.median(g[idx],axis=1)
            lo,hi=np.percentile(meds,[2.5,97.5])
            res[(s,n,c)]=(len(g),float(np.median(g)),float(lo),float(hi))
for s in ("bimodal","golf_course"):
    for n in ns:
        print(s,n," ".join(f"c{c}:{res[(s,n,c)][0]} {res[(s,n,c)][1]:.3g}[{res[(s,n,c)][2]:.3g},{res[(s,n,c)][3]:.3g}]" for c in cs))
# ratios n=20/n=6 projector
for s in ("bimodal","golf_course"):
    print(s,"ratio n20/n6:",[round(res[(s,20,c)][1]/res[(s,6,c)][1],3) for c in cs])
# LaTeX table rows (median with 95% CI)
def f(x): return f"{x:.2f}"
lines=[]
for s,lab in (("bimodal","half-rank"),("golf_course","projector")):
    for n in ns:
        lines.append(f"{lab} & {n} & "+" & ".join(f"{f(res[(s,n,c)][1])} [{f(res[(s,n,c)][2])}, {f(res[(s,n,c)][3])}]" for c in cs)+r" \\")
    lines.append(r"\hline")
open(OUT,"w").write("\n".join(lines[:-1])+"\n")
json.dump({f"{k[0]}_n{k[1]}_c{k[2]}":v for k,v in res.items()},open(OUT.replace(".tex",".json"),"w"),indent=0)
