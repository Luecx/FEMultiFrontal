#!/usr/bin/env python3
"""Matched FEMF / SuiteSparseQR runs; no third-party Python dependencies."""
import argparse
import csv
import os
from pathlib import Path
import statistics
import subprocess
import sys

DEFAULT_MATRICES = [
    "constraints_local", "constraints_distributed", "least_squares_tall",
    "grid3d_block", "random_general",
]
FIELDS = [
    "matrix", "threads", "solver", "mode", "ordering", "rank", "symbolic_s",
    "factor_s", "analyze_factor_s", "solve_s", "relative_residual_max",
]


def tokens(line):
    return dict(word.split("=", 1) for word in line.split() if "=" in word)


def run(command, environment, matrix, threads, solver, mode, ordering, repeat):
    print(f"\nMATRIX={matrix} THREADS={threads} SOLVER={solver} MODE={mode} ORDERING={ordering}", flush=True)
    print("COMMAND=" + " ".join(map(str, command)), flush=True)
    result = subprocess.run(command, env=environment, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, text=True, check=False)
    print(result.stdout, end="", flush=True)
    if result.returncode:
        raise RuntimeError(f"{solver}/{mode} failed with status {result.returncode}")
    lines = result.stdout.splitlines()
    info = next(tokens(line) for line in lines if line.startswith("solver="))
    trials = [tokens(line) for line in lines if line.startswith("trial=")]
    if len(trials) != repeat:
        raise RuntimeError(f"Expected {repeat} trials, found {len(trials)}")
    expected = min(int(info["matrix_m"]), int(info["matrix_n"]))
    if any(int(t["rank"]) != expected for t in trials):
        raise RuntimeError(f"{solver}/{mode} rank mismatch (expected full rank {expected})")
    def med(key):
        return statistics.median(float(t[key]) for t in trials)
    factor = med("factor_s")
    symbolic = med("symbolic_s") if solver == "spqr" else float(info["symbolic_s"])
    total = med("analyze_factor_s") if solver == "spqr" else symbolic + factor
    return dict(matrix=matrix, threads=threads, solver=solver, mode=mode,
                ordering=ordering, rank=expected, symbolic_s=symbolic,
                factor_s=factor, analyze_factor_s=total, solve_s=med("solve_s"),
                relative_residual_max=max(float(t["relative_residual"]) for t in trials))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--matrix-dir", type=Path, default=Path("benchmark/qr_matrices"))
    parser.add_argument("--matrices", nargs="+", default=DEFAULT_MATRICES)
    parser.add_argument("--threads", nargs="+", type=int, default=[1, 4, 16])
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--femf", default="build/native-omp/mfsolve")
    parser.add_argument("--spqr", default="build/native-omp/spqr_bench")
    parser.add_argument("--spqr-orderings", nargs="+", choices=["default","metis","colamd","amd","best"],
                        default=["default"])
    parser.add_argument("--spqr-modes", nargs="+", choices=["reuse","cold"], default=["reuse","cold"])
    parser.add_argument("--csv", type=Path, default=Path("qr-spqr-comparison.csv"))
    args = parser.parse_args()
    if args.repeat < 1 or any(t < 1 for t in args.threads):
        parser.error("repeat and threads must be positive")
    for exe in (args.femf, args.spqr):
        if not Path(exe).is_file():
            parser.error(f"Executable not found: {exe}")
    for matrix in args.matrices:
        if not (args.matrix_dir / (matrix + ".mtx")).is_file():
            parser.error(f"Matrix not found: {matrix}")
    env = os.environ.copy()
    env.update(OMP_DYNAMIC="FALSE", OMP_PROC_BIND="close", OMP_PLACES="cores",
               MKL_DYNAMIC="FALSE")
    # Write successful rows immediately so a later OOM/failure doesn't lose data.
    with args.csv.open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=FIELDS)
        writer.writeheader()
        for matrix in args.matrices:
            path = str(args.matrix_dir / (matrix + ".mtx"))
            for t in args.threads:
                # A process receives one requested budget. SuiteSparseQR
                # current releases parallelize dense BLAS, not TBB trees.
                femf_env = dict(env, OMP_NUM_THREADS=str(t), OPENBLAS_NUM_THREADS="1",
                                MKL_NUM_THREADS="1", BLIS_NUM_THREADS="1", GOTO_NUM_THREADS="1")
                spqr_env = dict(env, OMP_NUM_THREADS=str(t), OPENBLAS_NUM_THREADS=str(t),
                                MKL_NUM_THREADS=str(t), BLIS_NUM_THREADS=str(t), GOTO_NUM_THREADS=str(t))
                f = run([args.femf, path, "--factorization", "qr", "--threads", str(t),
                         "--repeat", str(args.repeat)], femf_env, matrix, t, "femf", "reuse",
                        "nd", args.repeat)
                writer.writerow(f)
                out.flush()
                for ordering in args.spqr_orderings:
                    for mode in args.spqr_modes:
                        s = run([args.spqr, path, "--mode", mode, "--ordering", ordering,
                                 "--tol", "none", "--threads", str(t), "--repeat", str(args.repeat)],
                                spqr_env, matrix, t, "spqr", mode, ordering, args.repeat)
                        writer.writerow(s)
                        out.flush()
                        # Ratio >1 means FEMF faster. Compare combined times
                        # even for cold mode where SPQR phase timings are internal.
                        ratio = s["analyze_factor_s"] / f["analyze_factor_s"]
                        print(f"COMPARISON matrix={matrix} threads={t} mode={mode} ordering={ordering} "
                              f"spqr_over_femf_analyze_factor={ratio:.4f}", flush=True)
    print(f"SUMMARY_CSV={args.csv}", flush=True)


if __name__ == "__main__":
    try:
        main()
    except (RuntimeError, ValueError, OSError, StopIteration, KeyError) as err:
        print(f"Benchmark failed: {err}", file=sys.stderr)
        sys.exit(1)
