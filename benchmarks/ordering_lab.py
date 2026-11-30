#!/usr/bin/env python3
"""Compare native orderings using exact symbolic fill, then optionally factorize winners."""
import argparse
import csv
import pathlib
import subprocess
import sys
import tempfile
import random
import statistics

METHODS = ["nd", "nd-seed", "nd-leaf48", "nd-leaf240", "nd-search",
           "nd-balanced", "nd-loose", "nd-normalized", "nd-exact",
           "nd-weighted-leaf", "nd-separator-degree"]

LEAVES = [8, 16, 24, 32, 48, 64, 80, 96, 120, 160, 240, 320]
MODEL = ["model_fronts", "model_relaxed", "model_panels", "model_max_front",
         "model_schur_flops", "model_panel_work", "model_copy_entries",
         "model_extend_entries", "model_zero_entries", "model_moved",
         "model_inherited", "model_factor_entries", "model_s"]
# Baseline phase times from the supplied haken ND profile. This is a
# provisional normalized proxy, not a regression fit or universal predictor.
WEIGHTS = {"model_schur_flops": 3.324167, "model_panel_work": 1.165475,
           "model_copy_entries": 0.189979, "model_extend_entries": 0.158900,
           "model_zero_entries": 0.150480, "model_fronts": 0.55,
           "model_factor_entries": 0.20}

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("matrix")
    p.add_argument("--binary", default="build/native/mfsolve")
    p.add_argument("--cpu", type=int, default=0)
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--methods", nargs="+")
    p.add_argument("--leaf-sweep", action="store_true")
    p.add_argument("--algorithms", action="store_true", help="second-generation algorithm sweep")
    p.add_argument("--combine", action="store_true",
                   help="also test exact/normalized combinations on selected leaves")
    p.add_argument("--sort", choices=["model", "flops"], default="model")
    p.add_argument("--numeric-top", type=int, default=0)
    p.add_argument("--repeat", type=int, default=3)
    a = p.parse_args()
    if a.repeat<1 or a.numeric_top<0:
        p.error("repeat must be positive and numeric-top nonnegative")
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
            cmd += ["--repeat", "1"] if numeric else ["--analyze-only"]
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
        methods = a.methods if a.methods is not None else ([] if a.leaf_sweep or a.combine or a.algorithms else METHODS)
        if a.leaf_sweep:
            methods += ["nd-leaf"+str(n) for n in LEAVES if n!=120]
        if a.combine:
            methods += [f"nd-leaf{n}-{mode}" for n in (16,32,48,64,96)
                        for mode in ("exact","normalized","exact-normalized")]
        if a.algorithms:
            methods += ["nd-leaf32","nd-halo","nd-halo-strong","nd-lookahead2",
                        "nd-lookahead3","nd-minfill","nd-halo-minfill","nd-multiway","nd-local-search"]
        results = []
        for method in dict.fromkeys(["nd"] + methods):
            f, _ = run(method)
            results.append((method, f))
        ref = results[0][1]
        def score(f):
            terms = [(w, float(f[k])/float(ref[k])) for k,w in WEIGHTS.items() if float(ref[k])>0]
            return sum(w*r for w,r in terms)/sum(w for w,_ in terms)
        results.sort(key=lambda x: score(x[1]) if a.sort=="model" else float(x[1]["factor_flops"]))
        winners = {name for name, _ in results[:a.numeric_top]} | ({"nd"} if a.numeric_top else set())
        timings = {name: [] for name in winners}
        rng = random.Random(381)
        for _ in range(a.repeat if winners else 0):
            order = sorted(winners)
            rng.shuffle(order)
            for name in order:
                _, trials = run(name, True)
                if len(trials)!=1:
                    raise RuntimeError("Expected one numeric trial for "+name)
                timings[name].extend(trials)
        writer = csv.writer(sys.stdout, lineterminator="\n")
        writer.writerow(["ordering","factor_nnz","factor_flops","max_front","factor_storage_mib",
                         "graph_ordering_s","permutation_symbolic_s","flop_ratio",
                         *MODEL,"model_ratio","factor_cpu_median_s","factor_cpu_mad_s",
                         "rank","nullity","inertia_positive","inertia_negative","inertia_zero","max_residual"])
        keys = ["rank_estimate","nullity_estimate","inertia_positive","inertia_negative","inertia_zero"]
        baseline = timings.get("nd", [])
        for name,f in results:
            numeric = [""]*8
            if name in timings:
                trials=timings[name]
                for key in keys:
                    if any(t[key]!=baseline[0][key] for t in trials):
                        raise RuntimeError("Numeric mismatch against ND: "+name+" "+key)
                times=[float(t["factor_cpu_s"]) for t in trials]
                med=statistics.median(times)
                numeric=[med,statistics.median(abs(t-med) for t in times),
                         *[trials[0][key] for key in keys],
                         max(float(t["relative_residual"]) for t in trials)]
            writer.writerow([name,*[f[key] for key in ("factor_nnz","factor_flops","max_front","factor_storage_mib",
                             "graph_ordering_s","permutation_symbolic_s")],float(f["factor_flops"])/float(ref["factor_flops"]),
                             *[f[k] for k in MODEL],score(f),*numeric])
            sys.stdout.flush()
if __name__ == "__main__":
    main()
