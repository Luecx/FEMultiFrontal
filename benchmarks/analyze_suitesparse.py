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
p.add_argument("--allow-catalog-mismatch", action="store_true",
               help="Compare equal reported ranks even if the historical catalog rank differs")
p.add_argument("--require-same-tolerance", action="store_true",
               help="Only compare timings for exactly equal reported absolute rank tolerances")
p.add_argument("--rank-report", action="store_true", help="Print all measured ranks, tolerances and residuals per matrix")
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
print("Unequal or missing reported QR ranks are excluded from ratios.")
if not a.allow_catalog_mismatch:
    print("Known catalog rank mismatches are excluded from ratios.")
if a.require_same_tolerance:
    print("Only identical reported absolute rank tolerances enter ratios.")
for (solver, threads, ordering), rs in groups.items():
    counts = collections.Counter(r["status"] for r in rs)
    ratios = collections.defaultdict(list)
    discordant = 0
    tolerance_diff = 0
    catalog_diff = sum(r.get("rank_matches_catalog") == "0" for r in rs)
    for r in rs:
        base = bases.get((solver, threads, r["matrix"]))
        if r["status"] != "ok" or not base:
            continue
        if (solver == "qr" and (not r["rank"] or not base["rank"])) or (
                r["rank"] and base["rank"] and float(r["rank"]) != float(base["rank"])):
            discordant += 1
            continue
        if a.require_same_tolerance:
            x, y = r.get("absolute_rank_tolerance"), base.get("absolute_rank_tolerance")
            if not x or not y or float(x) != float(y):
                tolerance_diff += 1
                continue
        if not a.allow_catalog_mismatch and (r.get("rank_matches_catalog") == "0" or base.get("rank_matches_catalog") == "0"):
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
    print(f"{solver} threads={threads:>2} {ordering:22} {dict(counts)} rank_diff={discordant} catalog_rank_diff={catalog_diff} tol_diff={tolerance_diff} {summary}")
for r in rows:
    if r["threads"] == "0":
        print(f"{r['matrix']} {r['status']}: {r['message']}")

if a.rank_report:
    print("\nRANK DIAGNOSTICS (catalog rank is informational, not a certificate)")
    for r in sorted(rows, key=lambda x: (x["matrix"], int(x["threads"]), x["ordering"])):
        if r["threads"] == "0":
            continue
        print(f"{r['matrix']:25} t={r['threads']:>2} {r['ordering']:25} "
              f"rank={r['rank'] or '-':>7} catalog={r.get('catalog_numerical_rank') or '-':>7} "
              f"tol={r.get('absolute_rank_tolerance') or '-':>23} "
              f"residual={r.get('residual') or '-':>16} "
              f"factor_s={r.get('factor_s') or '-':>14} status={r['status']}")
