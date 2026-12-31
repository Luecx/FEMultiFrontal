#!/usr/bin/env python3
"""Fast paired per-core LDLT screening with a persistent binary CSC cache."""
import argparse
import csv
import hashlib
import fcntl
import json
import math
import os
from pathlib import Path
import re
import statistics as st
import subprocess
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--baseline", type=Path, required=True)
p.add_argument("--candidate", type=Path, required=True)
p.add_argument("--root", type=Path, required=True)
p.add_argument("--summary", type=Path, required=True)
p.add_argument("--out", type=Path, required=True)
p.add_argument("--scratch", type=Path, default=Path("/tmp"))
p.add_argument("--cache", type=Path, default=None, help="Persistent FEMF binary matrix cache")
p.add_argument("--convert-only", action="store_true", help="Populate binary cache without measuring solvers")
p.add_argument("--all-exported", action="store_true", help="Convert all exported A/K/KT operators, including general operators (conversion only)")
p.add_argument("--cores", type=int, default=4)
p.add_argument("--matrix", action="append", default=[], help="Exact matrix path from summary.csv; repeat to select a development suite")
p.add_argument("--sample-seconds", type=float, default=5.0)
p.add_argument("--precheck-seconds", type=float, default=0.25)
p.add_argument("--warmups", type=int, default=1)
p.add_argument("--repeats", type=int, default=4, help="Measured factorizations per core and variant")
p.add_argument("--busy-limit", type=float, default=20.0)
p.add_argument("--cpu-wall-gap", type=float, default=5.0)
p.add_argument("--outlier-z", type=float, default=3.5)
p.add_argument("--outlier-floor", type=float, default=0.05, help="Minimum relative departure before marking a timing outlier")
args = p.parse_args()
if args.all_exported and (not args.convert_only or args.matrix):
    p.error("--all-exported requires --convert-only and excludes --matrix")
if (args.cores < 1 or args.sample_seconds <= 0 or args.precheck_seconds <= 0
        or args.repeats < 1 or args.warmups < 0 or not 0 <= args.busy_limit <= 100
        or not 0 <= args.cpu_wall_gap <= 100 or args.outlier_z <= 0 or args.outlier_floor < 0):
    p.error("Invalid sampling or repetition parameters")

def cpu_ticks():
    result = {}
    with open("/proc/stat") as f:
        for line in f:
            fields = line.split()
            if not fields or not re.fullmatch(r"cpu\d+", fields[0]):
                continue
            ticks = list(map(int, fields[1:9]))  # guest already included in user/nice
            result[int(fields[0][3:])] = (sum(ticks), ticks[3]+ticks[4])
    return result

def load(seconds):
    a = cpu_ticks()
    time.sleep(seconds)
    b = cpu_ticks()
    result = {}
    for cpu in a.keys() & b.keys():
        total = b[cpu][0]-a[cpu][0]
        idle = b[cpu][1]-a[cpu][1]
        if total > 0:
            result[cpu] = max(0.0, min(100.0, 100*(1-idle/total)))
    return result

def parse_cpulist(s):
    result = set()
    for part in s.strip().split(","):
        a, sep, b = part.partition("-")
        result.update(range(int(a), int(b)+1) if sep else [int(a)])
    return tuple(sorted(result))

allowed = os.sched_getaffinity(0)
groups = {}
for cpu in sorted(allowed):
    path = Path(f"/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list")
    if not path.is_file():
        p.error(f"Cannot verify physical core topology: {path}")
    siblings = parse_cpulist(path.read_text())
    groups.setdefault(siblings, []).append(cpu)
print(f"Sampling {len(allowed)} allowed logical CPUs / {len(groups)} physical cores "
      f"for {args.sample_seconds:g} seconds", flush=True)
if len(groups) < args.cores:
    p.error(f"Only {len(groups)} distinct physical cores allowed; reduce --cores")
initial = load(args.sample_seconds)
selection = []
for siblings, logical in groups.items():
    # Ignore groups with incomplete accounting rather than assuming idle.
    if not all(c in initial for c in siblings):
        continue
    cpu = min(logical, key=lambda c: (initial[c], c))
    selection.append((max(initial[c] for c in siblings), initial[cpu], cpu, siblings))
selection.sort()
if len(selection) < args.cores:
    p.error("Insufficient cores with complete CPU load samples")
selection = selection[:args.cores]
cpus = [c[2] for c in selection]
siblings_by_cpu = {c[2]: c[3] for c in selection}
args.out.mkdir(parents=True, exist_ok=False)
with (args.out/"selected_cpus.csv").open("w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["cpu", "siblings", "cpu_busy_pct", "max_sibling_busy_pct"])
    for busy, own, cpu, siblings in selection:
        w.writerow([cpu, ",".join(map(str,siblings)), own, busy])
        print(f"CPU {cpu:3} siblings={str(siblings):16} own={own:5.1f}% core_max={busy:5.1f}%", flush=True)
if selection[-1][0] > args.busy_limit:
    print("WARNING: some selected cores already exceed the busy limit", flush=True)
with args.summary.open() as f:
    input_rows = list(csv.DictReader(f))
    matrices = sorted({r["matrix"] for r in input_rows
                       if r["solver"] == "femf_ldlt" and r["status"] == "PASS"})
peak_by_matrix = {}
for r in input_rows:
    if r["solver"] == "femf_ldlt" and r["status"] == "PASS":
        try:
            peak = float(r["peak_rss_mib"])
            if math.isfinite(peak) and peak > 0:
                peak_by_matrix[r["matrix"]] = peak
        except (ValueError, KeyError, TypeError):
            pass

def memory_workers(name):
    # Admission estimate, not a hard memory cap. Leave headroom for variability.
    mem = {}
    with open("/proc/meminfo") as f:
        for line in f:
            k, _, v = line.partition(":")
            if k in ("MemAvailable", "MemTotal"):
                mem[k] = int(v.split()[0])*1024
    available = mem["MemAvailable"]
    # Respect cgroup v2 limits, including ancestor limits where visible.
    try:
        for line in Path("/proc/self/cgroup").read_text().splitlines():
            if line.startswith("0::"):
                base = Path("/sys/fs/cgroup")
                group = base / line[3:].lstrip("/")
                for g in (group, *group.parents):
                    if not g.is_relative_to(base):
                        break
                    limit = (g/"memory.max").read_text().strip()
                    if limit != "max":
                        available = min(available, max(0, int(limit)-int((g/"memory.current").read_text())))
                break
    except (OSError, ValueError):
        pass
    peak = peak_by_matrix.get(name)
    if peak is None:
        print("WARNING: missing baseline peak RSS; using one worker", flush=True)
        return 1
    budget = min(available*0.75, max(0, available-2*1024**3))
    per_job = peak*1024**2*1.35
    workers = min(len(cpus), int(budget/per_job))
    if workers < 1:
        raise RuntimeError(f"Insufficient estimated RAM: available={available/1024**3:.2f} GiB, peak={peak:.0f} MiB")
    return workers
if args.matrix:
    missing = set(args.matrix)-set(matrices)
    if missing:
        p.error(f"Requested matrices missing from passing LDLT suite: {sorted(missing)}")
    matrices = list(dict.fromkeys(args.matrix))
if not matrices and not args.all_exported:
    p.error("No passing LDLT matrices in summary")
env = {k:v for k,v in os.environ.items() if not k.startswith("FEMF_")}
env.update(OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
           OMP_DYNAMIC="FALSE", MKL_DYNAMIC="FALSE")
baseline, candidate = args.baseline.resolve(), args.candidate.resolve()
keys = ("rank_estimate", "nullity_estimate", "inertia_positive", "inertia_negative", "inertia_zero")
pair_fields = ["matrix","cpu","round","order","status","clean","error","retained_trials","excluded_trial_indices","a_filtered_factor_cpu_s","b_filtered_factor_cpu_s","a_filtered_numeric_cpu_s","b_filtered_numeric_cpu_s"]
for v in ("a","b"):
    pair_fields += [v+"_"+k for k in ("preload_pct","factor_cpu_s","numeric_cpu_s",
                                       "factor_wall_s","numeric_wall_s","wall_gap_pct","max_residual")]
pair_fields += list(keys)
summary_fields = ["matrix","status","pairs","clean_pairs","a_factor_cpu_s","b_factor_cpu_s",
                  "paired_speedup","paired_speedup_q25","paired_speedup_q75",
                  "a_numeric_cpu_s","b_numeric_cpu_s","numeric_speedup",
                  "a_factor_wall_s","b_factor_wall_s","wall_speedup",
                  "clean_paired_speedup","clean_numeric_speedup","filtered_paired_speedup","filtered_numeric_speedup","filtered_a_factor_cpu_s","filtered_b_factor_cpu_s","filtered_a_numeric_cpu_s","filtered_b_numeric_cpu_s","excluded_trials","retained_trials","rank","nullity",
                  "inertia_positive","inertia_negative","inertia_zero","max_residual"]
def geo(values):
    return math.exp(st.mean(math.log(v) for v in values))
def quantile(values, q):
    v = sorted(values)
    i = (len(v)-1)*q
    a = int(i)
    return v[a] + (i-a)*(v[min(a+1,len(v)-1)]-v[a])
def median_field(rows,k):
    return st.median(r[k] for r in rows)

def one_run(matrix, cpu, exe, log):
    current = load(args.precheck_seconds)
    siblings = siblings_by_cpu[cpu]
    preload = max(current.get(c,100.0) for c in siblings)
    cmd = ["taskset","-c",str(cpu),str(exe),str(matrix),
           "--matrix-type","symmetric","--ordering","nd","--threads","1"]
    with log.open("w") as f:
        for _ in range(args.warmups+args.repeats):
            subprocess.run(cmd,env=env,stdout=f,stderr=subprocess.STDOUT,check=True)
    trials = [dict(re.findall(r"(\w+)=([^\s]+)",l))
              for l in log.read_text().splitlines() if l.startswith("trial=")]
    if len(trials) != args.warmups+args.repeats:
        raise ValueError(f"Incomplete trials: {log}")
    signatures = {tuple(int(t[k]) for k in keys) for t in trials}
    residuals = [float(t["relative_residual"]) for t in trials]
    if len(signatures)!=1 or not all(math.isfinite(r) and r<=1e-8 for r in residuals):
        raise ValueError(f"Numerical verification failed: {log}")
    measured = trials[args.warmups:]
    fc,nc,fw,nw = (st.median(float(t[k]) for t in measured) for k in
                      ("factor_cpu_s","numeric_cpu_s","factor_s","numeric_total_s"))
    if not all(math.isfinite(x) and x>0 for x in (fc,nc,fw,nw)):
        raise ValueError(f"Invalid timings: {log}")
    gap = max(max(0.0,100*(1-float(t["factor_cpu_s"])/float(t["factor_s"])),
                  100*(1-float(t["numeric_cpu_s"])/float(t["numeric_total_s"])))
              for t in measured)
    return dict(preload_pct=preload,factor_cpu_s=fc,numeric_cpu_s=nc,
                factor_wall_s=fw,numeric_wall_s=nw,wall_gap_pct=gap,
                max_residual=max(residuals)),next(iter(signatures)),measured

with (args.out/"configuration.json").open("w") as f:
    json.dump(vars(args)|{"selected_cpus":cpus,"matrices":matrices},f,default=str,indent=2)
print(f"\n{len(matrices)} matrices x {len(cpus)} cores x {args.repeats} measured trials per variant; "
      f"{2*len(matrices)*len(cpus)*args.repeats} measured factorizations total",flush=True)

def outlier_indices(trials):
    # Apply the same two-sided rule separately within each pinned process.
    # Log times make relative deviations symmetric. Do not compare absolute
    # times across different CPUs or pool the two solver versions.
    if len(trials)<4:
        return set()
    flagged=set()
    for key in ("factor_cpu_s","numeric_cpu_s"):
        values=[math.log(float(t[key])) for t in trials]
        center=st.median(values)
        mad=st.median(abs(v-center) for v in values)
        cutoff=max(math.log1p(args.outlier_floor),args.outlier_z*1.4826*mad)
        flagged.update(i for i,v in enumerate(values) if abs(v-center)>cutoff)
    return flagged

def run_core(name, matrix, logdir, cpu, index):
    rows = []
    for round_index in range(1):
        order = "AB" if (index+round_index)%2==0 else "BA"
        row = dict(matrix=name,cpu=cpu,round=round_index+1,order=order,status="ERROR",clean=0)
        try:
            signatures=[]
            samples={}
            for v in order:
                result,sig,trials=one_run(matrix,cpu,baseline if v=="A" else candidate,
                                   logdir/f"cpu{cpu}_r{round_index+1}_{v}.log")
                row.update({v.lower()+"_"+k:val for k,val in result.items()})
                signatures.append(sig)
                samples[v]=trials
            if signatures[0]!=signatures[1]:
                raise ValueError(f"Rank/inertia mismatch: {signatures}")
            row.update(dict(zip(keys,signatures[0])),status="PASS")
            flagged=outlier_indices(samples["A"]) | outlier_indices(samples["B"])
            # Keep identical ordinal trial indices in both variants. Require
            # at least three remaining observations; otherwise retain all and
            # leave the raw logs available for a repeated measurement.
            keep=[i for i in range(args.repeats) if i not in flagged]
            if len(keep)<min(3,args.repeats):
                flagged=set()
                keep=list(range(args.repeats))
            row["retained_trials"]=len(keep)
            row["excluded_trial_indices"]=",".join(str(i+1) for i in sorted(flagged))
            for v in ("A","B"):
                for key in ("factor_cpu_s","numeric_cpu_s"):
                    row[v.lower()+"_filtered_"+key]=st.median(float(samples[v][i][key]) for i in keep)
            row["clean"]=int(all(row[v+"_preload_pct"]<=args.busy_limit and
                                 row[v+"_wall_gap_pct"]<=args.cpu_wall_gap for v in ("a","b")))
        except Exception as e:
            row["error"]=str(e)
        rows.append(row)
    return rows
def unpack(source, directory, allow_general=False):
    # Reuse only the same source revision (path, device, inode, size, mtime, ctime).
    source = source.resolve(strict=True)
    st_ = source.stat()
    identity=(str(source),st_.st_dev,st_.st_ino,st_.st_size,st_.st_mtime_ns,st_.st_ctime_ns)
    def cache_key(kind):
        return hashlib.sha256(repr((kind,*identity)).encode()).hexdigest()
    key=cache_key("femf-csc-v1-lower")
    directory.mkdir(mode=0o700,parents=True,exist_ok=True)
    target=directory/(key+".femf")
    general_target=directory/(cache_key("femf-csc-v1-full")+".femf")
    with (directory/(key+".lock")).open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if target.is_file() and target.stat().st_size>0:
            print(f"Binary matrix cache HIT: {source.name}",flush=True)
            return target
        if allow_general and general_target.is_file() and general_target.stat().st_size>0:
            print(f"Binary general matrix cache HIT: {source.name}",flush=True)
            return general_target
        print(f"Binary matrix cache MISS: {source.name}",flush=True)
        with tempfile.NamedTemporaryFile(dir=directory,prefix=key+".",delete=False) as f:
            temporary=Path(f.name)
            try:
                subprocess.run(["zstd","-dc",str(source)],stdout=f,check=True)
                f.flush()
                after=source.stat()
                if (after.st_dev,after.st_ino,after.st_size,after.st_mtime_ns,after.st_ctime_ns)!=(st_.st_dev,st_.st_ino,st_.st_size,st_.st_mtime_ns,st_.st_ctime_ns):
                    raise RuntimeError("Matrix source changed during decompression")
                if temporary.stat().st_size==0:
                    raise RuntimeError("Empty decompressed matrix")
                # The converter validates the original MatrixMarket input.
                # Publish only a successfully converted complete binary file.
                binary_tmp=Path(str(temporary)+".femf")
                try:
                    cmd=[str(baseline),str(temporary),"--convert",str(binary_tmp),"--matrix-type"]
                    result=subprocess.run(cmd+["symmetric"],env=env,text=True,capture_output=True)
                    if result.returncode:
                        if not allow_general or "GENERAL input is not numerically symmetric" not in result.stderr:
                            raise RuntimeError(f"Conversion failed for {source}: {result.stderr.strip()}")
                        print(f"General (nonsymmetric) operator: {source.name}",flush=True)
                        subprocess.run(cmd+["general"],env=env,check=True)
                        target=general_target
                    else:
                        print(result.stdout.strip(),flush=True)
                    if binary_tmp.stat().st_size<32:
                        raise RuntimeError("Incomplete FEMF binary output")
                    os.replace(binary_tmp,target)
                finally:
                    binary_tmp.unlink(missing_ok=True)
            finally:
                temporary.unlink(missing_ok=True)
    return target

if args.convert_only:
    if args.cache is None:
        p.error("--convert-only requires --cache")
    sources=[args.root/(name+".mtx.zst") for name in matrices]
    if args.all_exported:
        sources=sorted(set(sources)|{p for p in args.root.rglob("*.mtx.zst")
                       if re.search(r"_(?:A|K|KT)\.mtx\.zst$",p.name,re.IGNORECASE)})
    failures=[]
    for i,source in enumerate(sources,1):
        print(f"[{i}/{len(sources)}] {source.relative_to(args.root)}",flush=True)
        try:
            unpack(source,args.cache,allow_general=args.all_exported)
        except (OSError,ValueError,RuntimeError,subprocess.CalledProcessError) as e:
            print(f"ERROR: {e}",flush=True)
            failures.append(str(source))
    print(f"Prepared {len(sources)-len(failures)}/{len(sources)} binary matrices in {args.cache}",flush=True)
    if failures:
        raise SystemExit("Some matrix conversions failed; see preceding errors")
    raise SystemExit(0)

summaries=[]
failed=False
with (args.out/"pairs.csv").open("x",newline="") as pf, \
     (args.out/"comparison.csv").open("x",newline="") as sf, \
     tempfile.TemporaryDirectory(prefix="femf-fast-",dir=args.scratch) as tmp:
    pw=csv.DictWriter(pf,fieldnames=pair_fields)
    sw=csv.DictWriter(sf,fieldnames=summary_fields)
    pw.writeheader();sw.writeheader();pf.flush();sf.flush()
    cache_dir = args.cache if args.cache is not None else Path(tmp)
    for idx,name in enumerate(matrices):
        print(f"\n========== {idx+1}/{len(matrices)} {name} ==========",flush=True)
        logdir=args.out/name.replace("/","__")
        logdir.mkdir()
        matrix=unpack(args.root/(name+".mtx.zst"),cache_dir)
        rows=[]
        reference=None
        # Rotate CPU traversal per model, keeping AB/BA balanced.
        # One process per core and variant amortizes import and analysis.
        shift=idx%len(cpus)
        ordered=cpus[shift:]+cpus[:shift]
        workers = memory_workers(name)
        print(f"Workers: {workers}/{len(cpus)} (RAM admission estimate)",flush=True)
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures=[pool.submit(run_core,name,matrix,logdir,cpu,j+idx)
                     for j,cpu in enumerate(ordered)]
            for future in as_completed(futures):
                for row in future.result():
                    if row["status"]=="PASS":
                        signature=tuple(row[k] for k in keys)
                        if reference is not None and signature!=reference:
                            row.update(status="ERROR",clean=0,error="Cross-core rank/inertia mismatch")
                        else:
                            reference=signature
                    if row["status"]!="PASS":
                        failed=True
                    pw.writerow(row);pf.flush()
                    rows.append(row)
                    print(f"{len(rows):2}/{len(cpus)} CPU {row['cpu']:3} {row['order']} {row['status']} "
                          f"A={row.get('a_factor_cpu_s',float('nan')):.6f}s "
                          f"B={row.get('b_factor_cpu_s',float('nan')):.6f}s "
                          f"clean={row['clean']} {row.get('error','')}",flush=True)
        if args.cache is None:
            matrix.unlink()
        ok=[r for r in rows if r["status"]=="PASS"]
        clean=[r for r in ok if r["clean"]]
        summary=dict(matrix=name,status="PASS" if len(ok)==len(cpus) else "ERROR",
                     pairs=len(ok),clean_pairs=len(clean))
        if ok:
            ratios=[r["a_factor_cpu_s"]/r["b_factor_cpu_s"] for r in ok]
            for k in ("a_factor_cpu_s","b_factor_cpu_s","a_numeric_cpu_s","b_numeric_cpu_s",
                      "a_factor_wall_s","b_factor_wall_s"):
                summary[k]=median_field(ok,k)
            summary.update(paired_speedup=geo(ratios),
                           paired_speedup_q25=quantile(ratios,.25),
                           paired_speedup_q75=quantile(ratios,.75),
                           numeric_speedup=geo([r["a_numeric_cpu_s"]/r["b_numeric_cpu_s"] for r in ok]),
                           wall_speedup=geo([r["a_factor_wall_s"]/r["b_factor_wall_s"] for r in ok]),
                           max_residual=max(r[v+"_max_residual"] for r in ok for v in ("a","b")))
            summary.update(dict(zip(("rank","nullity","inertia_positive","inertia_negative","inertia_zero"),reference)))
        if ok:
            summary.update(
                filtered_paired_speedup=geo([r["a_filtered_factor_cpu_s"]/r["b_filtered_factor_cpu_s"] for r in ok]),
                filtered_numeric_speedup=geo([r["a_filtered_numeric_cpu_s"]/r["b_filtered_numeric_cpu_s"] for r in ok]),
                filtered_a_factor_cpu_s=median_field(ok,"a_filtered_factor_cpu_s"),
                filtered_b_factor_cpu_s=median_field(ok,"b_filtered_factor_cpu_s"),
                filtered_a_numeric_cpu_s=median_field(ok,"a_filtered_numeric_cpu_s"),
                filtered_b_numeric_cpu_s=median_field(ok,"b_filtered_numeric_cpu_s"),
                excluded_trials=sum(args.repeats-r["retained_trials"] for r in ok),
                retained_trials=sum(r["retained_trials"] for r in ok))
        if clean:
            summary.update(clean_paired_speedup=geo([r["a_factor_cpu_s"]/r["b_factor_cpu_s"] for r in clean]),
                           clean_numeric_speedup=geo([r["a_numeric_cpu_s"]/r["b_numeric_cpu_s"] for r in clean]))
        sw.writerow(summary);sf.flush();summaries.append(summary)
        print(f"SUMMARY {name} {summary['status']} pairs={len(ok)} clean={len(clean)} "
              f"A={summary.get('a_factor_cpu_s',float('nan')):.6f}s "
              f"B={summary.get('b_factor_cpu_s',float('nan')):.6f}s "
              f"speedup={summary.get('paired_speedup',float('nan')):.5f} "
              f"A_numeric={summary.get('a_numeric_cpu_s',float('nan')):.6f}s "
              f"B_numeric={summary.get('b_numeric_cpu_s',float('nan')):.6f}s "
              f"numeric={summary.get('numeric_speedup',float('nan')):.5f} "
              f"clean_speedup={summary.get('clean_paired_speedup',float('nan')):.5f} "
              f"filtered_speedup={summary.get('filtered_paired_speedup',float('nan')):.5f} "
              f"filtered_numeric={summary.get('filtered_numeric_speedup',float('nan')):.5f} "
              f"excluded_pairs={summary.get('excluded_trials',0)} "
              f"filtered_A={summary.get('filtered_a_factor_cpu_s',float('nan')):.6f}s "
              f"filtered_B={summary.get('filtered_b_factor_cpu_s',float('nan')):.6f}s "
              f"filtered_A_numeric={summary.get('filtered_a_numeric_cpu_s',float('nan')):.6f}s "
              f"filtered_B_numeric={summary.get('filtered_b_numeric_cpu_s',float('nan')):.6f}s",flush=True)
passing=[r for r in summaries if r["status"]=="PASS"]
if passing:
    s=[r["paired_speedup"] for r in passing]
    print(f"\nGeometric mean={geo(s):.5f} worst={min(s):.5f} wins={sum(v>1 for v in s)}/{len(s)}",flush=True)
print(f"Results: {args.out/'comparison.csv'} and {args.out/'pairs.csv'}",flush=True)
if failed:
    raise SystemExit("Some pairs failed; see pairs.csv and individual logs")
