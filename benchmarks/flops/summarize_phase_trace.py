#!/usr/bin/env python3
"""Aggregate disjoint PMU phase counts and report profiling perturbation."""
import csv, sys, statistics as st
from collections import defaultdict
from pathlib import Path
out=Path(sys.argv[1])
def read(path):
    rows=list(csv.DictReader(path.open()))
    for r in rows:
        for k in r:
            if k not in ("phase","event_set"): r[k]=float(r[k])
    return rows
event_fields={"compute":("instructions","hardware_flops"),
              "cache":("cache_references","cache_misses"),
              "dtlb":("dtlb_read_accesses","dtlb_read_misses")}
def ratio(a,b): return a/b if b else float("nan")
for case in ("haken-symmetric","spd-symmetric","spd-spd"):
    print("\n==========",case,"==========")
    for mode,(a,b) in event_fields.items():
        total=[read(p)[0] for p in sorted(out.glob(f"{case}-{mode}-total-*.csv"))]
        detail=[read(p) for p in sorted(out.glob(f"{case}-{mode}-detail-*.csv"))]
        if not total or not detail:
            print(mode,": no complete measurements")
            continue
        if any(r["coverage"]<0.98 for r in total+[x[0] for x in detail]):
            print(mode,": WARNING total PMU coverage below 98%; counts not reliable")
        med=lambda rows,k: st.median(r[k] for r in rows)
        dt=[x[0] for x in detail]
        base_cycles=med(total,"cycles")
        print(f"\n{mode}: total-only cycles={base_cycles:.0f} seconds={med(total,'seconds'):.6f} "
              f"{a}={med(total,a):.0f} {b}={med(total,b):.0f} "
              f"coverage={med(total,'coverage'):.3%}")
        print(f"detail cycles={med(dt,'cycles'):.0f} seconds={med(dt,'seconds'):.6f} "
              f"cycle_ratio={ratio(med(dt,'cycles'),base_cycles):.4f} "
              f"wall_ratio={ratio(med(dt,'seconds'),med(total,'seconds')):.4f}")
        g=defaultdict(list)
        for rows in detail:
            # Raw disjoint counts must partition each run's total.
            for field in ("cycles",a,b):
                if abs(sum(r[field] for r in rows[1:])-rows[0][field])>1:
                    raise RuntimeError(f"Unbalanced {field}: {case} {mode}")
            for r in rows[1:]: g[r["phase"]].append(r)
        phase_rows=[]
        for phase,rows in g.items():
            r={k:med(rows,k) for k in ("intervals","cycles",a,b,"coverage")}
            r["phase"]=phase
            r["cycles_pct"]=100*ratio(r["cycles"],med(dt,"cycles"))
            r["a_per_cycle"]=ratio(r[a],r["cycles"])
            r["b_per_cycle"]=ratio(r[b],r["cycles"])
            r["b_per_a"]=ratio(r[b],r[a])
            phase_rows.append(r)
        phase_rows.sort(key=lambda r:-r["cycles"])
        print(f"{'phase':22} {'cycles_M':>11} {'share_%':>8} {a:>20} {b:>20} {'a/cyc':>9} {'b/cyc':>9} {'b/a':>9} {'reads':>9} {'coverage':>9}")
        for r in phase_rows:
            print(f"{r['phase']:22} {r['cycles']/1e6:11.2f} {r['cycles_pct']:8.2f} "
                  f"{r[a]:20.0f} {r[b]:20.0f} {r['a_per_cycle']:9.3f} {r['b_per_cycle']:9.3f} "
                  f"{r['b_per_a']:9.3f} {r['intervals']:9.0f} {r['coverage']:9.3f}")
        with (out/f"{case}-{mode}-phases.csv").open("w") as f:
            w=csv.DictWriter(f,fieldnames=["phase","intervals","cycles","cycles_pct",a,b,"a_per_cycle","b_per_cycle","b_per_a","coverage"])
            w.writeheader(); w.writerows(phase_rows)
print("\nNotes: event counts are raw, not multiplex-scaled; require coverage >= 98%.")
print("Generic cache/TLB events are Linux PMU mappings, not guaranteed exact L1/L2/L3 or page-walk counts.")
print("Phase counts include profiler boundary overhead. Compare total-only vs detail; tiny phases with many reads are less reliable.")
