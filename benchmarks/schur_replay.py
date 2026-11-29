#!/usr/bin/env python3
"""Replay expensive real Schur shapes with synthetic, reproducible coefficients."""
import argparse
import collections
import csv
import subprocess
import sys

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("trace")
    p.add_argument("--binary", default="build/native/ldlt_kernels")
    p.add_argument("--cpu", type=int, default=0)
    p.add_argument("--tiles", type=int, nargs="+", default=[32])
    p.add_argument("--family", choices=["holes", "full"], default="holes")
    p.add_argument("--per-bin", type=int, default=3)
    p.add_argument("--rounds", type=int, default=7)
    p.add_argument("--warmups", type=int, default=2)
    a = p.parse_args()
    if a.family == "full" and a.tiles != [16]:
        p.error("--family full requires --tiles 16")
    if a.per_bin < 1:
        p.error("--per-bin must be positive")
    bins = collections.defaultdict(list)
    total = 0.0
    eligible = 0.0
    with open(a.trace) as f:
        for i, row in enumerate(csv.reader(f)):
            if not row or row[0] != "SCHUR_PATTERN":
                continue
            if len(row) != 9:
                raise ValueError(f"Bad trace row {i+1}: {row}")
            owner, width, origin, allocated, rank, active = map(int, row[1:7])
            elapsed = float(row[7])
            total += elapsed
            if active < 96 or rank < 8:
                continue
            ranges = [tuple(map(int, run.split(":"))) for run in row[8].split(";")]
            if (sum(hi-lo+1 for lo,hi in ranges) != active or
                ranges[0][0] < 0 or ranges[-1][1] >= width or origin+width > allocated):
                raise ValueError(f"Inconsistent pattern in row {i+1}")
            holes = ranges[-1][1]-ranges[0][0]+1-active
            key = ("small" if active <= 1024 else "medium" if active <= 2048 else "large",
                   "holes" if holes else "contiguous")
            bins[key].append((elapsed, i, owner, width, origin, allocated, rank, active, holes, row[8]))
            eligible += elapsed
    if not bins:
        sys.exit("No eligible SCHUR_PATTERN rows found; use FEMF_LDLT_TRACE_PATTERN=1")
    out = csv.writer(sys.stdout, lineterminator="\n")
    header = None
    selected = 0.0
    for key, cases in sorted(bins.items()):
        # Deduplicate exact shapes; the most expensive occurrence represents
        # a shape, not all calls in its bin. No extrapolation to full runtime.
        seen = set()
        count = 0
        for elapsed, i, owner, width, origin, allocated, rank, active, holes, runs in sorted(cases, reverse=True):
            shape = (width, origin, allocated, rank, runs)
            if shape in seen:
                continue
            seen.add(shape)
            count += 1
            selected += elapsed
            case = f"{i+1}"
            for tile in a.tiles:
                cmd = ["taskset", "-c", str(a.cpu), a.binary,
                       "--op", "schur-full" if a.family == "full" else "schur-replay", "--dim", str(width), "--rank", str(rank),
                       "--origin", str(origin), "--allocated", str(allocated),
                       "--active-runs", runs, "--tile", str(tile),
                       "--rounds", str(a.rounds), "--warmups", str(a.warmups)]
                print(f"case={case} bin={key} active={active} rank={rank} tile={tile}", file=sys.stderr, flush=True)
                result = subprocess.run(cmd, check=True, stdout=subprocess.PIPE, text=True)
                rows = list(csv.reader(result.stdout.splitlines()))
                expected = 9 if a.family == "full" else 5
                if len(rows) != expected:
                    raise RuntimeError(f"Expected {expected-1} validated variants: {rows}")
                if header is None:
                    header = rows[0]
                    out.writerow(["case", "owner", "active", "allocated", "holes", "trace_wall_s", "size_bin", "index_bin"]+header)
                elif header != rows[0]:
                    raise RuntimeError("Unexpected benchmark CSV header")
                for row in rows[1:]:
                    out.writerow([case,owner,active,allocated,holes,elapsed,*key]+row)
                sys.stdout.flush()
            if count >= a.per_bin:
                break
    print(f"trace_s={total:.6f} eligible_s={eligible:.6f} selected_call_s={selected:.6f}",file=sys.stderr)

if __name__ == "__main__":
    main()
