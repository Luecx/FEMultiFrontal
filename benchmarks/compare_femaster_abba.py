#!/usr/bin/env python3
"""ABBA screening of a serial LDLT candidate on exported FEMaster matrices."""
import argparse
import csv
import math
import os
from pathlib import Path
import queue
import re
import statistics
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor, as_completed

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--baseline", type=Path, required=True)
p.add_argument("--candidate", type=Path, required=True)
p.add_argument("--root", type=Path, required=True)
p.add_argument("--summary", type=Path, required=True)
p.add_argument("--out", type=Path, required=True)
p.add_argument("--cpus", default="0,4,8,12,16,20")
p.add_argument("--scratch", type=Path, default=Path("/tmp"))
args = p.parse_args()
cpus = list(map(int, args.cpus.split(",")))
if len(set(cpus)) != len(cpus) or not set(cpus) <= os.sched_getaffinity(0):
    p.error("CPUs must be distinct and in the current affinity mask")
env = {k:v for k,v in os.environ.items() if not k.startswith("FEMF_")}
env.update(OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
           OMP_DYNAMIC="FALSE", MKL_DYNAMIC="FALSE")
args.out.mkdir(parents=True, exist_ok=True)
with args.summary.open() as f:
    matrices = sorted({r["matrix"] for r in csv.DictReader(f)
                       if r["solver"] == "femf_ldlt" and r["status"] == "PASS"})
if not matrices:
    p.error("No passing LDLT matrices in summary")
available = queue.Queue()
for cpu in cpus:
    available.put(cpu)
fields = ["matrix", "cpu", "status", "a_factor_cpu_s", "b_factor_cpu_s",
          "paired_speedup", "a_numeric_cpu_s", "b_numeric_cpu_s", "rank", "nullity",
          "inertia_positive", "inertia_negative", "inertia_zero", "max_residual", "error"]
keys = ("rank_estimate", "nullity_estimate", "inertia_positive", "inertia_negative", "inertia_zero")

def run(name, index):
    cpu = available.get()
    row = dict(matrix=name, cpu=cpu, status="ERROR")
    try:
        logdir = args.out / name.replace("/", "__")
        logdir.mkdir()
        with tempfile.TemporaryDirectory(prefix="femf-abba-", dir=args.scratch) as tmp:
            matrix = Path(tmp)/"matrix.mtx"
            with matrix.open("wb") as f:
                subprocess.run(["zstd", "-dc", str(args.root/(name+".mtx.zst"))],
                               stdout=f, check=True)
            seq = "ABBA" if index % 2 == 0 else "BAAB"
            times, numerics, signatures, residuals = [], [], [], []
            for run_index, variant in enumerate(seq):
                exe = args.baseline if variant == "A" else args.candidate
                cmd = ["taskset", "-c", str(cpu), str(exe.resolve()), str(matrix),
                       "--matrix-type", "symmetric", "--ordering", "nd",
                       "--threads", "1"]
                log = logdir / f"{run_index}_{variant}.log"
                with log.open("w") as f:
                    for _ in range(3):
                        subprocess.run(cmd, env=env, stdout=f, stderr=subprocess.STDOUT, check=True)
                trials = [dict(re.findall(r"(\w+)=([^\s]+)", line))
                          for line in log.read_text().splitlines() if line.startswith("trial=")]
                if len(trials) != 3:
                    raise ValueError(f"Incomplete trials: {log}")
                for t in trials:
                    residual = float(t["relative_residual"])
                    if not math.isfinite(residual) or residual > 1e-8:
                        raise ValueError(f"Bad residual {residual}: {log}")
                    signatures.append(tuple(int(t[k]) for k in keys))
                    residuals.append(residual)
                times.append(statistics.median(float(t["factor_cpu_s"]) for t in trials[1:]))
                numerics.append(statistics.median(float(t["numeric_cpu_s"]) for t in trials[1:]))
            if len(set(signatures)) != 1:
                raise ValueError(f"Rank/inertia changed: {signatures}")
            rank, nullity, pos, neg, zero = signatures[0]
            a = statistics.median(t for t,v in zip(times,seq) if v=="A")
            b = statistics.median(t for t,v in zip(times,seq) if v=="B")
            ratios = []
            for i in (0,2):
                j,k = (i,i+1) if seq[i]=="A" else (i+1,i)
                ratios.append(times[j]/times[k])
            row.update(status="PASS", a_factor_cpu_s=a,b_factor_cpu_s=b,
                       paired_speedup=math.sqrt(ratios[0]*ratios[1]),
                       a_numeric_cpu_s=statistics.median(t for t,v in zip(numerics,seq) if v=="A"),
                       b_numeric_cpu_s=statistics.median(t for t,v in zip(numerics,seq) if v=="B"),
                       rank=rank,nullity=nullity,inertia_positive=pos,inertia_negative=neg,
                       inertia_zero=zero,max_residual=max(residuals))
    except Exception as exc:
        row["error"] = str(exc)
    finally:
        available.put(cpu)
    return row

with (args.out/"comparison.csv").open("x",newline="") as stream:
    writer=csv.DictWriter(stream,fieldnames=fields)
    writer.writeheader()
    results=[]
    with ThreadPoolExecutor(max_workers=len(cpus)) as pool:
        futures=[pool.submit(run,name,i) for i,name in enumerate(matrices)]
        for future in as_completed(futures):
            row=future.result()
            results.append(row)
            writer.writerow(row)
            stream.flush()
            print(f"{len(results)}/{len(matrices)} {row['matrix']} {row['status']} "
                  f"A={row.get('a_factor_cpu_s',float('nan')):.6f}s "
                  f"B={row.get('b_factor_cpu_s',float('nan')):.6f}s "
                  f"speedup={row.get('paired_speedup',float('nan')):.4f} "
                  f"{row.get('error','')}",flush=True)
    passing=[r["paired_speedup"] for r in results if r["status"]=="PASS"]
    if passing:
        print(f"Geometric mean={math.exp(statistics.mean(map(math.log,passing))):.5f} "
              f"worst={min(passing):.5f} wins={sum(s>1 for s in passing)}/{len(passing)}",flush=True)
    if len(passing)!=len(results):
        raise SystemExit("Some matrix comparisons failed; inspect logs")
