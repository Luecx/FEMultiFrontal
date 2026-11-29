#!/usr/bin/env python3
"""Focused hole-tolerant Schur benchmark sweep (CSV to stdout)."""
import argparse
import itertools
import subprocess
import sys

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--binary", default="build/native/ldlt_kernels")
    p.add_argument("--cpu", type=int, default=0)
    p.add_argument("--rounds", type=int, default=7)
    p.add_argument("--warmups", type=int, default=2)
    p.add_argument("--dims", nargs="+", type=int, default=[128, 512, 1536])
    p.add_argument("--tiles", nargs="+", type=int, default=[16, 32])
    p.add_argument("--ranks", nargs="+", type=int, default=[8, 32, 63])
    p.add_argument("--layouts", nargs="+", default=["holes", "tail", "contiguous"])
    a = p.parse_args()
    first = True
    for dim, tile, rank, layout in itertools.product(a.dims, a.tiles, a.ranks, a.layouts):
        cmd = ["taskset", "-c", str(a.cpu), a.binary, "--op", "schur-holes",
               "--dim", str(dim), "--tile", str(tile), "--rank", str(rank),
               "--origin", "19", "--layout", layout, "--rounds", str(a.rounds),
               "--warmups", str(a.warmups)]
        print(f"dim={dim} tile={tile} rank={rank} layout={layout}", file=sys.stderr, flush=True)
        output = subprocess.run(cmd, check=True, stdout=subprocess.PIPE, text=True).stdout.splitlines()
        if len(output) != 9:
            raise RuntimeError(f"Expected eight validated candidates: {output}")
        if first:
            print(output[0])
            first = False
        for line in output[1:]:
            print(line)
        sys.stdout.flush()
if __name__ == "__main__":
    main()
