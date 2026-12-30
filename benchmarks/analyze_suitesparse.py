#!/usr/bin/env python3
"""Compare matched successful cases; report coverage and rank disagreements."""
import argparse
import collections
import csv
import math
from pathlib import Path
import statistics

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("csv", type=Path)
p.add_argument("--baseline", default="nd")
a = p.parse_args()
with a.csv.open() as f:
    rows = list(csv.DictReader(f))

groups = collections.defaultdict(list)
for row in rows:
    if row["threads"] != "0":
        groups[(row["solver"], row["threads"], row["ordering"])].append(row)
bases = {(r["solver"], r["threads"], r["matrix"]): r for r in rows if
         r["ordering"] == a.baseline and r["status"] == "ok"}
print("Ratios = baseline/candidate (>1 faster); geometric mean over matched OK cases.")
print("Known catalog rank mismatches and unequal reported ranks are excluded from ratios.")
for (solver, threads, ordering), rs in groups.items():
    counts = collections.Counter(r["status"] for r in rs)
    ratios = collections.defaultdict(list)
    discordant = 0
    catalog_diff = sum(r.get("rank_matches_catalog") == "0" for r in rs)
    for r in rs:
        base = bases.get((solver, threads, r["matrix"]))
        if r["status"] != "ok" or not base:
            continue
        if r["rank"] and base["rank"] and float(r["rank"]) != float(base["rank"]):
            discordant += 1
            continue
        if r.get("rank_matches_catalog") == "0" or base.get("rank_matches_catalog") == "0":
            continue
        for metric in ("factor_s", "analyze_factor_s", "total_s"):
            try:
                x, y = float(base[metric]), float(r[metric])
                if min(x, y) > 0 and math.isfinite(x) and math.isfinite(y):
                    ratios[metric].append(x / y)
            except ValueError:
                pass
    summary = " ".join(f"{k}={statistics.geometric_mean(v):.3f}x(n={len(v)})"
                       for k, v in ratios.items() if v)
    print(f"{solver} threads={threads:>2} {ordering:22} {dict(counts)} rank_diff={discordant} catalog_rank_diff={catalog_diff} {summary}")
for r in rows:
    if r["threads"] == "0":
        print(f"{r['matrix']} {r['status']}: {r['message']}")
