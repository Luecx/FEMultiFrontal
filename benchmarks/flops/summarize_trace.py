#!/usr/bin/env python3
"""Aggregate ratios from counts, not arithmetic means of per-call rates."""
import csv, math, sys, statistics as st
from collections import defaultdict
from pathlib import Path
out=Path(sys.argv[1])
def read(p):
    rows=list(csv.DictReader(p.open()))
    for r in rows:
        for k in r:
            if k!="kernel": r[k]=float(r[k])
    return rows
def sums(rows):
    measured=[r for r in rows if math.isfinite(r["cycles"]) and r["cycles"]>0 and math.isfinite(r["hardware_flops"])]
    work=sum(r["useful_flops"] for r in measured)
    cycles=sum(r["cycles"] for r in measured)
    fp=sum(r["hardware_flops"] for r in measured)
    total=sum(r["useful_flops"] for r in rows)
    return dict(calls=len(rows),measured=len(measured),useful=total,coverage=work/total if total else 0,
                measured_useful=work,cycles=cycles,hardware=fp,fpc=work/cycles if cycles else math.nan,
                hardware_fpc=fp/cycles if cycles else math.nan)
for case in ("haken-symmetric","spd-symmetric","spd-spd"):
    print("\n==",case,"==")
    for v in "AB":
        rows=[read(p)[0] for p in sorted(out.glob(f"{case}-total-*-{v}.csv"))]
        med=lambda k: st.median(r[k] for r in rows)
        print(f"{v} factor-only: seconds={med('seconds'):.6f} cycles={med('cycles'):.0f} "
              f"hardware_flops={med('hardware_flops'):.0f} hardware_FLOP/cycle={med('hardware_fpc'):.3f} "
              f"peak_pct={100*med('hardware_fpc')/16:.2f}")
    groups={}
    for v in "AB":
        rows=read(out/f"{case}-detail-{v}.csv")
        factor=rows[0]; rows=rows[1:]
        print(f"{v} detail factor: cycles={factor['cycles']:.0f} hardware_flops={factor['hardware_flops']:.0f}")
        g=defaultdict(list)
        for r in rows:
            g[r["kernel"]].append(r)
        for kernel,items in [("ALL",rows),*sorted(g.items())]:
            a=sums(items)
            print(f"{v} {kernel:17} calls={a['calls']:6} useful={a['useful']:.0f} measured={a['measured']:5} "
                  f"coverage={a['coverage']:.2%} cycles={a['cycles']:.0f} hw_flops={a['hardware']:.0f} "
                  f"useful_fpc={a['fpc']:.3f} hw_fpc={a['hardware_fpc']:.3f}")
        # Fixed logical bins shared across variants. Strides remain in raw CSV.
        buckets=defaultdict(list)
        for r in rows:
            n=int(r["n"]); k=int(r["k"])
            lo=2**(n.bit_length()-1)
            buckets[(r["kernel"],lo,k)].append(r)
        groups[v]={key:sums(items) for key,items in buckets.items()}
    keys=sorted(set(groups["A"])|set(groups["B"]),key=lambda key:-max(groups[v].get(key,{}).get("useful",0) for v in "AB"))
    print("Largest workload bins (n in [n_lo,2*n_lo), exact k):")
    print("kernel,n_lo,k,A_work,B_work,A_coverage,B_coverage,A_useful_fpc,B_useful_fpc")
    for key in keys[:25]:
        a=groups["A"].get(key,{}); b=groups["B"].get(key,{})
        print(",".join(map(str,key))+f",{a.get('useful',0):.0f},{b.get('useful',0):.0f},"
              f"{a.get('coverage',0):.4f},{b.get('coverage',0):.4f},{a.get('fpc',math.nan):.3f},{b.get('fpc',math.nan):.3f}")
    with (out/f"{case}-bins.csv").open("w") as f:
        fields=["variant","kernel","n_lo","k","calls","measured","useful","coverage","measured_useful","cycles","hardware","fpc","hardware_fpc"]
        w=csv.DictWriter(f,fieldnames=fields); w.writeheader()
        for v in "AB":
            for (kernel,n,k),a in groups[v].items():
                w.writerow(dict(variant=v,kernel=kernel,n_lo=n,k=k,**a))
