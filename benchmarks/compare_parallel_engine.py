#!/usr/bin/env python3
"""Paired wall-clock comparison of two OpenMP FEMF builds on FEMaster exports."""
import argparse
import csv
import hashlib
import math
import os
from pathlib import Path
import re
import statistics
import subprocess
import tempfile

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--baseline", type=Path, required=True)
p.add_argument("--candidate", type=Path, required=True)
p.add_argument("--root", type=Path, required=True)
p.add_argument("--cache", type=Path, required=True)
p.add_argument("--out", type=Path, required=True)
p.add_argument("--matrix", action="append", default=[],
               help="Relative exported name without .mtx.zst; defaults to all A/K exports")
p.add_argument("--mode", action="append", choices=["symmetric", "spd"],
               help="Use spd only for known positive definite matrices")
p.add_argument("--threads", default="1,2,4,8,16,32")
p.add_argument("--cpus", default=",".join(map(str, range(32))))
p.add_argument("--pairs", type=int, default=2, help="AB/BA pairs per configuration")
args = p.parse_args()
counts = sorted(set(map(int, args.threads.split(","))))
cpus = list(map(int, args.cpus.split(",")))
if not counts or min(counts) < 1 or max(counts) > len(cpus) or args.pairs < 1:
    p.error("Invalid threads, CPU list or pair count")
if len(set(cpus)) != len(cpus) or not set(cpus) <= os.sched_getaffinity(0):
    p.error("CPUs must be distinct and allowed by current affinity")
def physical(cpu):
    path = Path(f"/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list")
    return path.read_text().strip()
if len({physical(c) for c in cpus}) != len(cpus):
    p.error("CPU list includes SMT siblings; choose distinct physical cores")
args.root = args.root.resolve(strict=True)
args.cache.mkdir(parents=True, exist_ok=True)
args.out.mkdir(parents=True, exist_ok=True)
bins = {"A": args.baseline.resolve(strict=True), "B": args.candidate.resolve(strict=True)}
modes = args.mode or ["symmetric"]
sources = [(args.root / (name + ".mtx.zst")).resolve(strict=True) for name in args.matrix]
if not sources:
    sources = sorted(set(args.root.glob("**/FEMF_EXPORT_0001_A.mtx.zst")) |
                     set(args.root.glob("**/FEMF_EXPORT_0001_K.mtx.zst")))
if not sources:
    p.error("No exported matrices found")
if any(not s.is_relative_to(args.root) for s in sources):
    p.error("Matrix outside root")
env = {k:v for k,v in os.environ.items() if not k.startswith("FEMF_")}
env.update(OMP_DYNAMIC="FALSE", OMP_PROC_BIND="close", OMP_PLACES="cores",
           OMP_MAX_ACTIVE_LEVELS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
env.pop("GOMP_CPU_AFFINITY", None)
for key in ("OMP_DISPLAY_ENV", "OMP_DISPLAY_AFFINITY"):
    env.pop(key, None)

def cached(source):
    source = source.resolve()
    s = source.stat()
    identity = (str(source), s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns)
    key = hashlib.sha256(repr(("femf-csc-v1-lower", *identity)).encode()).hexdigest()
    dest = args.cache / (key + ".femf")
    if not dest.is_file():
        with tempfile.TemporaryDirectory(dir=args.cache) as tmp:
            matrix = Path(tmp) / "matrix.mtx"
            converted = Path(tmp) / "matrix.femf"
            with matrix.open("wb") as stream:
                subprocess.run(["zstd", "-dc", str(source)], stdout=stream, check=True)
            subprocess.run([str(bins["A"]), str(matrix), "--convert", str(converted),
                            "--matrix-type", "symmetric"], check=True, env=env)
            converted.replace(dest)
    return dest

def run(name, matrix, mode, threads, variant, pair):
    logfile = args.out / f"{name.replace('/', '__')}_{mode}_{threads}t_{pair}_{variant}.log"
    e = dict(env, OMP_NUM_THREADS=str(threads))
    cmd = ["/usr/bin/time", "-f", "RESOURCE peak_rss_kib=%M",
           "taskset", "-c", ",".join(map(str, cpus[:threads])),
           str(bins[variant]), str(matrix), "--matrix-type", mode,
           "--ordering", "nd", "--threads", str(threads), "--repeat", "1"]
    if mode == "symmetric":
        cmd += ["--ldlt-block-size", "64", "--ldlt-supernode-size", "96",
                "--pivot-tolerance", "0.01", "--rank-tolerance", "1e-9"]
    else:
        cmd += ["--block-size", "128", "--supernode-size", "128"]
    with logfile.open("w") as log:
        proc = subprocess.run(cmd, env=e, stdout=log, stderr=subprocess.STDOUT)
    if proc.returncode:
        raise RuntimeError(f"Failed: {logfile}")
    data = {}
    for line in logfile.read_text().splitlines():
        if line.startswith(("trial=", "ldlt_block_size=", "RESOURCE ")):
            data.update(re.findall(r"(\w+)=([^\s]+)", line))
    factor, solve = float(data["factor_s"]), float(data["solve_s"])
    residual = float(data["relative_residual"])
    if not all(map(math.isfinite, (factor, solve, residual))) or residual > 1e-8:
        raise RuntimeError(f"Invalid numerical result: {logfile}")
    row = dict(matrix=name, mode=mode, threads=threads, variant=variant, pair=pair,
               factor_s=factor, solve_s=solve, numeric_s=factor+solve,
               rss_mib=float(data["peak_rss_kib"])/1024, residual=residual,
               rank=data.get("rank_estimate", ""), positive=data.get("inertia_positive", ""),
               negative=data.get("inertia_negative", ""), zero=data.get("inertia_zero", ""),
               delays=data.get("delayed_candidates", ""), pivots2=data.get("pivots_2x2", ""),
               solve_tasks=data.get("solve_tasks", ""))
    print(f"{name} {mode} {threads:2d}t {variant} pair={pair} "
          f"factor={factor:.6f}s solve={solve:.6f}s rss={row['rss_mib']:.1f}MiB "
          f"tasks={row['solve_tasks']} residual={residual:.3e}", flush=True)
    return row

failures = 0
with (args.out/"trials.csv").open("w", newline="") as raw, \
     (args.out/"summary.csv").open("w", newline="") as summary:
    raw_writer = summary_writer = None
    for source in sources:
        name = str(source.relative_to(args.root)).removesuffix(".mtx.zst")
        matrix = cached(source)
        for mode in modes:
            for threads in counts:
                try:
                    rows = []
                    for pair in range(args.pairs):
                        for variant in ("AB" if pair%2==0 else "BA"):
                            row = run(name, matrix, mode, threads, variant, pair)
                            if raw_writer is None:
                                raw_writer = csv.DictWriter(raw, fieldnames=list(row))
                                raw_writer.writeheader()
                            raw_writer.writerow(row)
                            raw.flush()
                            rows.append(row)
                    def med(variant, field):
                        return statistics.median(r[field] for r in rows if r["variant"]==variant)
                    signatures = {(r["rank"],r["positive"],r["negative"],r["zero"]) for r in rows}
                    if len(signatures)!=1:
                        raise RuntimeError(f"Rank/inertia changed: {signatures}")
                    result = dict(matrix=name, mode=mode, threads=threads, status="PASS", error="")
                    for field in ("factor_s","solve_s","numeric_s","rss_mib"):
                        a,b=med("A",field),med("B",field)
                        result[field+"_A"]=a
                        result[field+"_B"]=b
                        result[field+"_A_over_B"]=a/b if b else math.nan
                    result["candidate_tasks"]=min(int(r["solve_tasks"] or 0)
                                                  for r in rows if r["variant"]=="B")
                    result["max_residual"]=max(r["residual"] for r in rows)
                    print(f"SUMMARY {name} {mode} {threads}t "
                          f"factor_SP={result['factor_s_A_over_B']:.3f} "
                          f"solve_SP={result['solve_s_A_over_B']:.3f} "
                          f"numeric_SP={result['numeric_s_A_over_B']:.3f}", flush=True)
                except (RuntimeError, ValueError, KeyError) as error:
                    failures += 1
                    result = dict(matrix=name,mode=mode,threads=threads,status="FAIL",error=str(error))
                    print(f"FAIL {name} {mode} {threads}t: {error}", flush=True)
                fields = ["matrix","mode","threads","status","error"]
                for field in ("factor_s","solve_s","numeric_s","rss_mib"):
                    fields += [field+"_A",field+"_B",field+"_A_over_B"]
                fields += ["candidate_tasks","max_residual"]
                if summary_writer is None:
                    summary_writer = csv.DictWriter(summary, fieldnames=fields)
                    summary_writer.writeheader()
                summary_writer.writerow(result)
                summary.flush()
print(f"COMPLETE failures={failures} out={args.out}")
raise SystemExit(int(failures != 0))
