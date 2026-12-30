#!/usr/bin/env python3
"""Compare local QR pivot quality sweeps against the fixed 0.01 baseline."""
import argparse
import csv
import math
from pathlib import Path
import statistics


def value(row, key):
    try:
        x = float(row[key])
        return x if math.isfinite(x) else None
    except (ValueError, TypeError, KeyError):
        return None


def quality(row):
    # For failed/preflight rows retain the requested quality so failures
    # are not silently excluded from the coverage table.
    requested = value(row, "requested_local_pivot_quality")
    return requested if requested is not None else value(row, "local_pivot_quality")


def key(row):
    return row["matrix"], row["ordering"], row["threads"]


def matched_speed(base, row):
    if base is None or base["status"] != "ok" or row["status"] != "ok":
        return None
    if value(base, "local_pivot_quality") != .01 or value(row, "local_pivot_quality") is None:
        return None
    if not base.get("matrix_sha256") or base["matrix_sha256"] != row.get("matrix_sha256"):
        return None
    for field in ("rank", "absolute_rank_tolerance"):
        x, y = value(base, field), value(row, field)
        if x is None or y is None or x != y:
            return None
    x, y = value(base, "factor_s"), value(row, "factor_s")
    return x / y if x is not None and y is not None and min(x, y) > 0 else None


def fmt(x, digits=5):
    return "-" if x is None else f"{x:.{digits}g}"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path, nargs="+")
    args = parser.parse_args()
    rows = []
    for path in args.csv:
        with path.open() as f:
            rows.extend(r for r in csv.DictReader(f) if r.get("implementation") == "femf")
    if not rows:
        parser.error("no FEMF rows found")
    # Explicit measured baseline, with failed rows retained for coverage.
    bases = {key(r): r for r in rows if quality(r) == .01}
    if not bases:
        parser.error("no measured quality=0.01 baseline")
    seen = set()
    for r in rows:
        ident = (key(r), quality(r))
        if ident in seen and ident[1] is not None:
            parser.error(f"duplicate result {ident}")
        seen.add(ident)
    print("SPEEDUP = factor time at quality=0.01 / candidate; only valid, matching input, rank and tolerance.")
    print("Deltas are diagnostic; a smaller reported rank is not by itself better.")
    groups = {}
    for r in sorted(rows, key=lambda x: (x["matrix"], x["ordering"], int(x["threads"]),
                                          quality(x) if quality(x) is not None else -1)):
        q = quality(r)
        base = bases.get(key(r))
        speed = matched_speed(base, r)
        rank = value(r, "rank")
        old_rank = value(base, "rank") if base else None
        delta = rank - old_rank if rank is not None and old_rank is not None else None
        rows_max, cols_max = value(r, "numeric_max_front_rows"), value(r, "numeric_max_front_cols")
        front = f"{fmt(rows_max, 10)}x{fmt(cols_max, 10)}"
        print(f"{r['matrix']:25} {r['ordering']:20} t={r['threads']:>2} "
              f"q={fmt(q):>7} factor_s={fmt(value(r,'factor_s')):>9} speedup={fmt(speed):>7} "
              f"rank={fmt(rank,10):>5} delta={fmt(delta,10):>5} "
              f"delays={fmt(value(r,'delayed_pivots'),10):>8} front={front:>12} "
              f"R={fmt(value(r,'r_entries'),10):>9} H={fmt(value(r,'reflector_entries'),10):>9} "
              f"peak_mib={fmt(value(r,'peak_front_contribution_mib')):>8} "
              f"min_pivot={fmt(value(r,'minimum_pivot')):>9} "
              f"residual={fmt(value(r,'residual')):>10} AP_QR={fmt(value(r,'factorization_error')):>10} "
              f"Q_orth={fmt(value(r,'orthogonality_error')):>10} status={r['status']}")
        group = groups.setdefault((q, r["ordering"], r["threads"]), [0, 0, []])
        group[0] += 1
        group[1] += r["status"] == "ok"
        if speed is not None:
            group[2].append(speed)
    print("\nSUMMARY (geometric means use only matched ranks; coverage may differ)")
    for (q, order, t), (total, ok, speeds) in sorted(groups.items(), key=lambda x: (
            x[0][0] if x[0][0] is not None else -1, x[0][1], int(x[0][2]))):
        print(f"q={fmt(q):>7} {order:20} t={t:>2} ok={ok}/{total} "
              f"matched={len(speeds)}/{total} "
              f"geomean_speedup={fmt(statistics.geometric_mean(speeds) if speeds else None)}")


if __name__ == "__main__":
    main()
