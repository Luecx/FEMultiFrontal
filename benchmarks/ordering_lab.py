#!/usr/bin/env python3
"""Compare native orderings using exact symbolic fill, then optionally factorize winners."""
import argparse
import csv
import pathlib
import subprocess
import sys
import tempfile

METHODS = ["nd", "nd-seed", "nd-leaf48", "nd-leaf240", "nd-search",
           "nd-balanced", "nd-loose", "nd-normalized", "nd-exact",
           "nd-weighted-leaf", "nd-separator-degree"]

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("matrix")
    p.add_argument("--binary", default="build/native/mfsolve")
    p.add_argument("--cpu", type=int, default=0)
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--methods", nargs="+", choices=METHODS, default=METHODS)
    p.add_argument("--numeric-top", type=int, default=0)
    p.add_argument("--repeat", type=int, default=3)
    a = p.parse_args()
    if a.threads != 1:
        p.error("This initial pinned sweep is serial; use mfsolve directly for parallel tests.")
    with tempfile.TemporaryDirectory() as tmp:
        matrix = pathlib.Path(a.matrix)
        if matrix.suffix == ".zst":
            target = pathlib.Path(tmp) / matrix.stem
            with target.open("wb") as out:
                subprocess.run(["zstd", "-dc", str(matrix)], stdout=out, check=True)
            matrix = target
        def run(method, numeric=False):
            cmd = ["taskset", "-c", str(a.cpu), a.binary, str(matrix),
                   "--matrix-type", "symmetric", "--threads", str(a.threads),
                   "--ordering", method]
            cmd += ["--repeat", str(a.repeat)] if numeric else ["--analyze-only"]
            print(" ".join(cmd), file=sys.stderr, flush=True)
            result = subprocess.run(cmd, check=True, stdout=subprocess.PIPE, text=True)
            fields = {}
            trials = []
            for line in result.stdout.splitlines():
                pairs = dict(item.split("=", 1) for item in line.split() if "=" in item)
                if line.startswith("trial="):
                    trials.append(pairs)
                else:
                    fields.update(pairs)
            return fields, trials
        results = []
        for method in dict.fromkeys(["nd"] + a.methods):
            f, _ = run(method)
            results.append((method, f))
        ref = float(results[0][1]["factor_flops"])
        results.sort(key=lambda x: float(x[1]["factor_flops"]))
        writer = csv.writer(sys.stdout, lineterminator="\n")
        writer.writerow(["ordering","factor_nnz","factor_flops","max_front","factor_storage_mib",
                         "graph_ordering_s","permutation_symbolic_s","flop_ratio","factor_cpu_median_s",
                         "rank","nullity","inertia_positive","inertia_negative","inertia_zero","max_residual"])
        winners = {name for name, _ in results[:a.numeric_top]} | ({"nd"} if a.numeric_top else set())
        import statistics
        for name, f in results:
            numeric = [""] * 7
            if name in winners:
                _, trials = run(name, True)
                if not trials:
                    raise RuntimeError("No numeric trials for "+name)
                keys = ["rank_estimate","nullity_estimate","inertia_positive","inertia_negative","inertia_zero"]
                for key in keys:
                    if len({t[key] for t in trials}) != 1:
                        raise RuntimeError("Inconsistent numeric "+key+" for "+name)
                numeric = [statistics.median(float(t["factor_cpu_s"]) for t in trials),
                           *[trials[0][key] for key in keys],
                           max(float(t["relative_residual"]) for t in trials)]
            writer.writerow([name,*[f[key] for key in ("factor_nnz","factor_flops","max_front","factor_storage_mib",
                             "graph_ordering_s","permutation_symbolic_s")],float(f["factor_flops"])/ref,*numeric])
            sys.stdout.flush()
if __name__ == "__main__":
    main()
