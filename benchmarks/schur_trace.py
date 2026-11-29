#!/usr/bin/env python3
"""Summarize serial FEMF_LDLT_TRACE_SCHUR by work shape, not front count alone."""
import argparse
import collections
import csv
import sys

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace")
    args = parser.parse_args()
    groups = collections.defaultdict(lambda: [0, 0, 0.0, 0, 0])
    count = 0
    seconds = 0.0
    with open(args.trace) as stream:
        for row in csv.reader(stream):
            if not row or row[0] != "SCHUR_TRACE":
                continue
            if len(row) != 12:
                raise ValueError(f"Malformed trace row: {row}")
            owner, width, origin, rank, active, first, last, runs, holes, tile = map(int, row[1:11])
            elapsed = float(row[11])
            size_bin = next((f"<= {x}" for x in (32, 96, 128, 256, 512, 1024, 2048, 4096) if active <= x), "> 4096")
            rank_bin = next((f"<= {x}" for x in (1, 4, 8, 16, 32, 48, 64) if rank <= x), "> 64")
            hole_bin = "none" if not holes else "<= 1%" if holes * 100 <= active + holes else "<= 5%" if holes * 20 <= active + holes else "> 5%"
            key = (size_bin, rank_bin, hole_bin)
            g = groups[key]
            g[0] += 1
            g[1] += active * (active + 1) * rank
            g[2] += elapsed
            g[3] += holes
            g[4] += active
            count += 1
            seconds += elapsed
    if not count:
        sys.exit("No SCHUR_TRACE rows found")
    total_flops = sum(g[1] for g in groups.values())
    print(f"flushes={count} schur_wall_s={seconds:.6f} logical_GFLOP={total_flops/1e9:.6f}")
    print("active_bin,rank_bin,internal_holes,flushes,logical_GFLOP,wall_s,time_pct,flop_pct")
    for key, (n, flops, t, _, _) in sorted(groups.items(), key=lambda item: -item[1][2]):
        print(f"{','.join(key)},{n},{flops/1e9:.6f},{t:.6f},{100*t/max(seconds,1e-300):.3f},{100*flops/max(total_flops,1):.3f}")
if __name__ == "__main__":
    main()
