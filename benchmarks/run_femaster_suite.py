#!/usr/bin/env python3
"""Single-thread FEMF LLT/LDLT and MKL PARDISO SPD/indefinite suite."""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
from pathlib import Path
import re
import statistics
import subprocess
import tempfile

MODES = ("femf_llt", "femf_ldlt", "mkl_llt", "mkl_ldlt")
FIELDS = ("matrix", "kind", "solver", "status", "returncode", "n", "stored_entries",
          "preparation_s", "factor_s", "solve_s", "numeric_s", "total_s",
          "factor_mad_s", "max_residual", "peak_rss_mib", "rank", "nullity",
          "inertia_positive", "inertia_negative", "inertia_zero", "perturbed_pivots",
          "trials", "log")


def kv(line):
    return dict(re.findall(r"(\w+)=([^\s]+)", line))


def median(trials, key):
    return statistics.median(float(t[key]) for t in trials)


def dimensions(path):
    with path.open() as f:
        header = f.readline()
        if not header.lower().startswith("%%matrixmarket matrix coordinate real "):
            raise ValueError(f"Unexpected Matrix Market header: {header}")
        for line in f:
            if line.strip() and not line.lstrip().startswith("%"):
                return tuple(map(int, line.split()))
    raise ValueError("Missing dimensions")


def parse(log, mode, rc, count, warmups):
    lines = log.read_text(errors="replace").splitlines()
    data = {}
    trials = []
    for line in lines:
        if line.startswith("trial="):
            trials.append(kv(line))
        else:
            data.update(kv(line))
    all_trials = trials
    if mode.startswith("femf"):
        trials = trials[warmups:]
    result = dict(returncode=rc, trials=len(trials), status="ERROR")
    try:
        if mode == "femf_llt":
            prep = sum(float(data[k]) for k in ("ordering_s", "permutation_s", "symbolic_s"))
        elif mode == "femf_ldlt":
            prep = float(data["preparation_s"])
        else:
            prep = float(data["analysis_s"])
        result["preparation_s"] = prep
    except (ValueError, KeyError):
        pass
    if "peak_rss_kib" in data:
        result["peak_rss_mib"] = int(data["peak_rss_kib"]) / 1024
    if all_trials:
        try:
            residuals = [float(t["relative_residual"]) for t in all_trials]
            result["max_residual"] = max(residuals) if all(map(math.isfinite, residuals)) else float("inf")
        except (ValueError, KeyError):
            result["max_residual"] = float("inf")
        last = all_trials[-1]
        for src, dst in (("rank_estimate", "rank"), ("nullity_estimate", "nullity"),
                         ("inertia_positive", "inertia_positive"),
                         ("inertia_negative", "inertia_negative"),
                         ("inertia_zero", "inertia_zero"),
                         ("perturbed_pivots", "perturbed_pivots")):
            # PARDISO SPD does not report indefinite inertia.
            if src in last and not (mode == "mkl_llt" and src.startswith("inertia_")):
                result[dst] = last[src]
    if len(trials) == count:
        try:
            factors = [float(t["factor_s"]) for t in trials]
            solves = [float(t["solve_s"]) for t in trials]
            if not all(math.isfinite(x) and x >= 0 for x in factors + solves):
                raise ValueError("Invalid timings")
            fm = statistics.median(factors)
            numeric = statistics.median(a+b for a,b in zip(factors, solves))
            result.update(factor_s=fm, solve_s=statistics.median(solves), numeric_s=numeric,
                          factor_mad_s=statistics.median(abs(x-fm) for x in factors))
            if "preparation_s" in result:
                result["total_s"] = result["preparation_s"] + numeric
        except (ValueError, KeyError):
            return result
    if result.get("max_residual", 0) > 1e-8 or data.get("residuals_ok") == "0":
        result["status"] = "BAD_RESIDUAL"
    elif rc == 0 and len(trials) == count and "total_s" in result and "max_residual" in result:
        result["status"] = "PASS"
    else:
        errors = " ".join(line.lower() for line in lines if "error" in line.lower() or "failed" in line.lower())
        if "not numerically symmetric" in errors or "not symmetric" in errors:
            result["status"] = "NONSYMMETRIC"
        elif mode == "mkl_llt" and "phase=22 failed with error=-4" in errors:
            result["status"] = "LLT_REJECT"
        elif mode == "femf_llt" and any(word in errors for word in
                    ("non-positive", "nonpositive", "not positive definite", "positive definiteness",
                     "non-spd", "non spd")):
            result["status"] = "LLT_REJECT"
    return result


def discover(root):
    for manifest in sorted(root.glob("*/manifest.json")):
        record = json.loads(manifest.read_text())
        if record.get("status") != "PASS":
            print(f"SKIP {manifest.parent.name}: export status {record.get('status')}", flush=True)
            continue
        for operator in record["operators"]:
            kind = operator["kind"].upper()
            if kind not in {"K", "KT", "A"}:
                continue
            path = manifest.parent / operator["file"]
            if not path.is_file():
                raise FileNotFoundError(path)
            yield f"{manifest.parent.name}/{path.name.removesuffix('.mtx.zst')}", kind, path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--scratch", type=Path, default=Path("/tmp"))
    parser.add_argument("--cpu", default="0")
    parser.add_argument("--repeat", type=int, default=6)
    parser.add_argument("--warmups", type=int, default=2)
    parser.add_argument("--case", action="append", help="Only named model(s)")
    parser.add_argument("--kind", choices=("all", "A", "K"), default="all")
    args = parser.parse_args()
    if args.repeat < 1 or args.warmups < 0:
        parser.error("Invalid repeats/warmups")
    repo = Path(__file__).resolve().parent.parent
    femf = repo / "build/native/mfsolve"
    mkl = repo / "build/native/mkl_pardiso_bench"
    for exe in (femf, mkl, Path("/usr/bin/time")):
        if not exe.is_file():
            parser.error(f"Missing executable: {exe}")
    root = args.root.resolve()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    (out / "logs").mkdir(exist_ok=True)
    env = os.environ.copy()
    for k in list(env):
        if k.startswith("FEMF_"):
            del env[k]
    env.update(OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
               OMP_DYNAMIC="FALSE", MKL_DYNAMIC="FALSE", MKL_INTERFACE_LAYER="LP64")
    matrices = [(name, kind, path) for name, kind, path in discover(root)
                if (not args.case or name.split("/")[0] in args.case)
                and (args.kind=="all" or (args.kind=="A" and kind=="A") or
                     (args.kind=="K" and kind in {"K", "KT"}))]
    if not matrices:
        parser.error("No completed exported matrices selected")
    print(f"{len(matrices)} matrices, {len(MODES)} solver configurations, CPU {args.cpu}", flush=True)
    summary = out / "summary.csv"
    # Exclusive creation protects earlier results from accidental replacement.
    with summary.open("x", newline="") as stream, tempfile.TemporaryDirectory(
            prefix="femf-suite-", dir=args.scratch) as work:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        for index, (name, kind, source) in enumerate(matrices):
            path = Path(work) / "matrix.mtx"
            print(f"\n========== {name} ==========", flush=True)
            with path.open("wb") as target:
                subprocess.run(["zstd", "-dc", str(source)], stdout=target, check=True)
            try:
                n, cols, entries = dimensions(path)
                if n != cols:
                    raise ValueError(f"Nonsquare operator: {name}")
                # Alternate execution order to reduce systematic drift.
                modes = MODES if index % 2 == 0 else tuple(reversed(MODES))
                rows = {}
                for mode in modes:
                    if mode.startswith("femf"):
                        cmd = [str(femf), str(path), "--matrix-type",
                               "spd" if mode == "femf_llt" else "symmetric",
                               "--ordering", "nd", "--threads", "1",
                               "--repeat", str(args.repeat+args.warmups)]
                    else:
                        cmd = [str(mkl), str(path), "--mtype",
                               "2" if mode == "mkl_llt" else "-2",
                               "--threads", "1", "--repeat", str(args.repeat),
                               "--warmups", str(args.warmups)]
                    log = out / "logs" / (name.replace("/", "__") + "__" + mode + ".log")
                    with log.open("w") as f:
                        rc = subprocess.run(["taskset", "-c", args.cpu, "/usr/bin/time",
                                             "-f", "peak_rss_kib=%M", *cmd],
                                            env=env, stdout=f, stderr=subprocess.STDOUT).returncode
                    row = parse(log, mode, rc, args.repeat, args.warmups)
                    row.update(matrix=name, kind=kind, solver=mode, n=n,
                               stored_entries=entries, log=str(log.relative_to(out)))
                    rows[mode] = row
                # A successful LLT of a rank-deficient or indefinite matrix
                # is not evidence that the matrix was SPD.
                ldlt = rows["femf_ldlt"]
                nonspd = ldlt["status"] == "PASS" and (
                    int(ldlt.get("nullity", 0)) > 0 or int(ldlt.get("inertia_negative", 0)) > 0)
                for mode in MODES:
                    row = rows[mode]
                    if nonspd and mode.endswith("_llt") and row["status"] == "PASS":
                        row["status"] = "PASS_NONSPD"
                    writer.writerow(row)
                    stream.flush()
                    print(f"{mode:12} {row['status']:16} "
                          f"factor={row.get('factor_s', float('nan')):.6f}s "
                          f"total={row.get('total_s', float('nan')):.6f}s "
                          f"residual={row.get('max_residual', float('nan')):.3e}", flush=True)
            finally:
                path.unlink(missing_ok=True)
    print(f"\nResults: {summary}", flush=True)


if __name__ == "__main__":
    main()
