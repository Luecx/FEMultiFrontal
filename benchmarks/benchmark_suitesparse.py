#!/usr/bin/env python3
"""Versioned SuiteSparse collection benchmark. Python standard library only."""
import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import re
import resource
import statistics
import subprocess
import sys
import tarfile
import tempfile
import time
import urllib.parse
import urllib.request

ROOT = Path(__file__).resolve().parent.parent
TIERS = ("quick", "dev", "extended", "full")
ORDERINGS = ("nd", "colamd", "nd-ccolamd", "nd-ccolamd-refined")
BASE_URL = "https://sparse.tamu.edu/MM"
FIELDS = ("solver matrix category ordering threads status rows cols catalog_nnz catalog_numerical_rank rank_matches_catalog matrix_sha256 implementation tolerance_policy requested_local_pivot_quality local_pivot_quality "
          "factor_s symbolic_s ordering_s permutation_s preparation_s analyze_factor_s solve_s total_s "
          "rank estimated_rank factorization_rank delayed_pivots numeric_max_front_rows numeric_max_front_cols absolute_rank_tolerance minimum_pivot factorization_error orthogonality_error residual structural_flops r_nnz_bound r_entries reflector_entries "
          "tree_work_span_ratio peak_front_contribution_mib spqr_r_storage_stat "
          "cholmod_peak_mib wall_s message log").split()


def read_cases(solver, tier, names):
    with (ROOT / "benchmarks" / f"suitesparse_{solver}.csv").open() as f:
        rows = list(csv.DictReader(f))
    if names:
        unknown = set(names) - {r["matrix"] for r in rows}
        if unknown:
            raise ValueError(f"Unknown matrix for {solver}: {sorted(unknown)}")
    rows = [r for r in rows if (r["matrix"] in names if names else
                               TIERS.index(r["set"]) <= TIERS.index(tier))]
    return rows


def matrix_header(f):
    header = f.readline().decode("ascii").strip().lower().split()
    if len(header) != 5 or header[:3] != ["%%matrixmarket", "matrix", "coordinate"]:
        raise ValueError("not a coordinate Matrix Market file")
    field, symmetry = header[3:]
    if field not in ("real", "integer", "pattern") or symmetry not in ("general", "symmetric"):
        raise ValueError(f"unsupported Matrix Market type {field}/{symmetry}")
    return field, symmetry


def normalize(src, dst, case):
    # The current FEMF importer accepts real/general and real/symmetric only.
    # Preserve real numbers verbatim; integer/pattern representations become
    # their exact FP64 numeric equivalents. Do not remove zeros or transpose.
    field, symmetry = matrix_header(src)
    dst.write(f"%%MatrixMarket matrix coordinate real {symmetry}\n".encode())
    for line in src:
        if line.lstrip().startswith(b"%") or not line.strip():
            dst.write(line)
            continue
        m, n, z = map(int, line.split())
        if (m, n) != (int(case["rows"]), int(case["cols"])):
            raise ValueError("matrix dimensions disagree with versioned catalog")
        if not 0 <= z <= 2_000_000:
            raise ValueError("matrix exceeds stored-entry safety limit")
        dst.write(line)
        break
    else:
        raise ValueError("missing Matrix Market dimensions")
    count = 0
    for line in src:
        if not line.strip() or line.lstrip().startswith(b"%"):
            dst.write(line)
            continue
        if field == "pattern":
            i, j = line.split()
            line = i + b" " + j + b" 1\n"
        elif field == "integer":
            i, j, val = line.split()
            v = int(val)
            if int(float(v)) != v:
                raise ValueError("integer cannot be represented exactly in FP64")
            line = i + b" " + j + b" " + val + b"\n"
        dst.write(line)
        count += 1
    if count != z:
        raise ValueError(f"expected {z} stored entries, got {count}")


def get_matrix(case, cache, base_url, offline):
    group, name = case["matrix"].split("/")
    directory = cache / group
    path = directory / (name + ".mtx")
    if path.is_file():
        return path
    if offline:
        raise FileNotFoundError(f"matrix not cached: {path}")
    directory.mkdir(parents=True, exist_ok=True)
    url = f"{base_url.rstrip('/')}/{urllib.parse.quote(group)}/{urllib.parse.quote(name)}.tar.gz"
    print(f"DOWNLOAD {case['matrix']} {url}", flush=True)
    # No extractall: only copy the expected regular matrix member; cache atomically.
    with tempfile.TemporaryDirectory(dir=directory) as tmp:
        archive = Path(tmp) / "matrix.tar.gz"
        normalized = Path(tmp) / "matrix.mtx"
        req = urllib.request.Request(url, headers={"User-Agent": "FEMF-benchmark/1.0"})
        with urllib.request.urlopen(req, timeout=60) as response, archive.open("wb") as target:
            size = 0
            for chunk in iter(lambda: response.read(1024 * 1024), b""):
                size += len(chunk)
                if size > 200 * 1024**2:
                    raise ValueError("archive exceeds 200 MiB limit")
                target.write(chunk)
        with tarfile.open(archive, "r:gz") as tar:
            member = tar.getmember(f"{name}/{name}.mtx")
            if not member.isfile() or member.size > 200 * 1024**2:
                raise ValueError("invalid or oversized matrix archive member")
            with tar.extractfile(member) as src, normalized.open("wb") as dst:
                normalize(src, dst, case)
        os.replace(normalized, path)
    return path


def tokens(line):
    return dict(re.findall(r"(\w+)=([^\s]+)", line))


def parse_output(output):
    meta, trials = {}, []
    for line in output.splitlines():
        if line.startswith("trial="):
            trials.append(tokens(line))
        else:
            meta.update(tokens(line))
    return meta, trials


def number(d, key):
    try:
        v = float(d[key])
        return v if math.isfinite(v) else None
    except (ValueError, KeyError):
        return None


def median(trials, key):
    v = [number(t, key) for t in trials]
    return statistics.median(v) if v and all(x is not None for x in v) else None


def flop_count(meta):
    for k in ("factor_flops_structural", "factor_flops", "symbolic_flops"):
        v = number(meta, k)
        if v is not None:
            return v
    return None


def summarize(output, solver, external=False):
    meta, trials = parse_output(output)
    result = {k: number(meta, k) for k in ("r_nnz_bound", "tree_work_span_ratio")}
    result["structural_flops"] = flop_count(meta)
    result["local_pivot_quality"] = number(meta, "local_pivot_quality")
    result["factor_s"] = median(trials, "factor_s")
    result["solve_s"] = median(trials, "solve_s")
    residuals = [number(t, "relative_residual") for t in trials]
    result["residual"] = max(residuals) if residuals and all(x is not None for x in residuals) else None
    result["rank"] = median(trials, "rank") if solver == "qr" else median(trials, "rank_estimate")
    result["estimated_rank"] = median(trials, "estimated_rank")
    for k in ("factorization_rank", "delayed_pivots", "numeric_max_front_rows", "numeric_max_front_cols",
              "absolute_rank_tolerance", "minimum_pivot"):
        result[k] = median(trials, k)
    # A median can hide a differing rank or threshold across repetitions.
    for key in ("rank", "absolute_rank_tolerance"):
        if key == "rank" and solver != "qr":
            continue
        vals = [number(t, key) for t in trials]
        if len(set(vals)) > 1:
            result["message"] = f"inconsistent {key} across trials"
            result[key] = None
        elif vals:
            result[key] = vals[0]
    checks = [tokens(line) for line in output.splitlines() if line.startswith("verification=")]
    for k in ("factorization_error", "orthogonality_error"):
        values = [number(check, k) for check in checks]
        result[k] = max(values) if values and all(v is not None for v in values) else None
    for k in ("r_entries", "reflector_entries", "peak_front_contribution_mib",
              "spqr_r_storage_stat", "cholmod_peak_mib"):
        result[k] = median(trials, k)
    result["symbolic_s"] = median(trials, "symbolic_s") if external else number(meta, "symbolic_s")
    result["ordering_s"] = number(meta, "ordering_s")
    result["permutation_s"] = number(meta, "permutation_s")
    prep = (number(meta, "preparation_s") if solver == "ldlt" else
            sum(result[k] or 0 for k in ("ordering_s", "permutation_s", "symbolic_s")))
    # LDLT preparation_s includes graph construction, ordering and symbolics.
    result["preparation_s"] = prep
    result["analyze_factor_s"] = (median(trials, "analyze_factor_s") if external else
        prep + result["factor_s"] if prep is not None and result["factor_s"] is not None else None)
    a, b = result["analyze_factor_s"], result["solve_s"]
    result["total_s"] = a + b if a is not None and b is not None else None
    return result, len(trials)


def invoke(cmd, threads, timeout, memory_gib, log):
    env = os.environ.copy()
    for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS"):
        env[k] = str(threads)
    env.update(OMP_DYNAMIC="FALSE", OMP_PROC_BIND="close", OMP_PLACES="cores", MKL_DYNAMIC="FALSE")
    def limits():
        if memory_gib:
            size = int(memory_gib * 1024**3)
            resource.setrlimit(resource.RLIMIT_AS, (size, size))
    start = time.monotonic()
    with log.open("w") as f:
        f.write("COMMAND " + json.dumps(cmd) + "\n")
        f.flush()
        try:
            proc = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, env=env,
                                  timeout=timeout, preexec_fn=limits)
            status = "ok" if proc.returncode == 0 else f"exit_{proc.returncode}"
        except subprocess.TimeoutExpired:
            status = "timeout"
        except OSError as exc:
            f.write(str(exc) + "\n")
            status = "launch_error"
    return status, log.read_text(errors="replace"), time.monotonic() - start


def femf_cmd(args, path, ordering, threads):
    cmd = [str(args.binary), str(path), "--ordering", ordering, "--threads", str(threads)]
    if args.solver == "qr":
        cmd += ["--factorization", "qr", "--supernode-size", str(args.supernode),
                "--hybrid-leaf-size", str(args.leaf), "--front-diagnostics"]
        if args.verify_qr:
            cmd += ["--verify-qr"]
        if args.static_pivots:
            cmd += ["--qr-static-pivots"]
        if args.rank_tolerance is not None:
            cmd += ["--rank-tolerance", str(args.rank_tolerance)]
        if args.local_pivot_quality is not None:
            cmd += ["--local-pivot-quality", str(args.local_pivot_quality)]
    else:
        cmd += ["--matrix-type", "spd" if args.solver == "llt" else "symmetric"]
    return cmd


def benchmark(args, cases):
    args.output.mkdir(parents=True, exist_ok=False)
    logs = args.output / "logs"
    logs.mkdir()
    manifest = args.output / "manifest.csv"
    with manifest.open("w") as f:
        w = csv.DictWriter(f, fieldnames=cases[0].keys())
        w.writeheader()
        w.writerows(cases)
    config = vars(args).copy()
    config["manifest_sha256"] = hashlib.sha256(manifest.read_bytes()).hexdigest()
    config["commit"] = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT,
                                      capture_output=True, text=True).stdout.strip()
    (args.output / "config.json").write_text(json.dumps(config, default=str, indent=2))
    orderings = args.orderings or (ORDERINGS if args.solver == "qr" else ("nd",))
    with (args.output / "results.csv").open("w") as f, (args.output / "results.jsonl").open("w") as j:
        writer = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore")
        writer.writeheader()
        def record(case, ordering, threads, status, **metrics):
            row = dict(solver=args.solver, matrix=case["matrix"], category=case["category"],
                       ordering=ordering, threads=threads, status=status,
                       rows=case["rows"], cols=case["cols"], catalog_nnz=case["nnz"], matrix_sha256=case.get("sha256"), **metrics)
            row.setdefault("implementation", "spqr" if ordering.startswith("spqr-") else "femf")
            if row["implementation"] == "femf" and args.solver == "qr":
                row["requested_local_pivot_quality"] = args.local_pivot_quality
            row["catalog_numerical_rank"] = case.get("catalog_numerical_rank", "")
            if row["catalog_numerical_rank"] and row.get("rank") is not None:
                row["rank_matches_catalog"] = int(float(row["catalog_numerical_rank"]) == row["rank"])
            writer.writerow(row)
            j.write(json.dumps(row, allow_nan=False) + "\n")
            f.flush()
            j.flush()
            print(json.dumps(row, allow_nan=False), flush=True)
        for i, case in enumerate(cases, 1):
            tag = case["matrix"].replace("/", "__")
            print(f"MATRIX={i}/{len(cases)} {case['matrix']}", flush=True)
            try:
                path = get_matrix(case, args.cache, args.base_url, args.offline)
            except Exception as exc:
                record(case, "-", 0, "download_error", message=str(exc))
                continue
            with path.open("rb") as matrix_file:
                digest = hashlib.sha256()
                for chunk in iter(lambda: matrix_file.read(1024 * 1024), b""):
                    digest.update(chunk)
                case["sha256"] = digest.hexdigest()
            eligible = False
            thresholds = set()
            threshold_conflict = False
            for ordering in orderings:
                log = logs / f"{tag}__{ordering}__analyze.log"
                cmd = femf_cmd(args, path, ordering, 1) + ["--analyze-only"]
                status, out, elapsed = invoke(cmd, 1, args.timeout, args.memory_gib, log)
                meta, _ = parse_output(out)
                flops = flop_count(meta)
                if status != "ok" or flops is None or flops > args.max_gflops * 1e9:
                    msg = ("preflight_" + status if status != "ok" else
                           "missing_flop_estimate" if flops is None else "flop_limit")
                    for t in args.threads:
                        record(case, ordering, t, msg, structural_flops=flops,
                               wall_s=elapsed, log=str(log))
                    continue
                eligible = True
                for t in args.threads:
                    log = logs / f"{tag}__{ordering}__t{t}.log"
                    cmd = femf_cmd(args, path, ordering, t) + ["--repeat", str(args.repeat)]
                    status, out, elapsed = invoke(cmd, t, args.timeout * args.repeat, args.memory_gib, log)
                    metrics, count = summarize(out, args.solver)
                    if status == "ok" and (count != args.repeat or metrics["factor_s"] is None or
                                            metrics["residual"] is None or metrics["residual"] > 1e-8):
                        status = "validation_error"
                    if args.solver == "qr":
                        if status == "ok" and (metrics.get("rank") is None or
                                                metrics.get("message") or
                                                (not args.static_pivots and metrics.get("absolute_rank_tolerance") is None)):
                            status = "validation_error"
                        if (status == "ok" and args.local_pivot_quality is not None and
                                metrics.get("local_pivot_quality") != args.local_pivot_quality):
                            status = "validation_error"
                        if args.verify_qr and status == "ok" and any(
                                metrics.get(k) is None or metrics[k] > 1e-10
                                for k in ("factorization_error", "orthogonality_error")):
                            status = "validation_error"
                        # Threshold is independent of ordering and threads. Even a failed
                        # solve can provide a valid reported threshold for rank diagnosis.
                        if "inconsistent absolute_rank_tolerance" in metrics.get("message", ""):
                            threshold_conflict = True
                        threshold = metrics.get("absolute_rank_tolerance")
                        if count == args.repeat and threshold is not None and not metrics.get("message"):
                            thresholds.add(threshold)
                    record(case, ordering, t, status, **metrics, wall_s=elapsed, log=str(log),
                           implementation="femf", tolerance_policy="relative" if args.rank_tolerance is not None else "default")
            if args.spqr:
                for spqr_order in args.spqr_orderings:
                    for policy in args.spqr_tol:
                        # Keep the old default reference label for compatibility.
                        label = f"spqr-{spqr_order}" + ("" if policy == "default" else f"-{policy}")
                        for t in args.threads:
                            attrs = dict(implementation="spqr", tolerance_policy=policy)
                            if not eligible:
                                record(case, label, t, "no_eligible_femf_ordering", **attrs)
                                continue
                            if policy == "same" and (len(thresholds) != 1 or threshold_conflict):
                                record(case, label, t, "missing_or_inconsistent_femf_tolerance",
                                       message=f"found {len(thresholds)} distinct reported thresholds; repeat_conflict={threshold_conflict}", **attrs)
                                continue
                            target = next(iter(thresholds)) if policy == "same" else None
                            # Python repr round-trips the exact binary64 value from FEMF.
                            tol_arg = repr(target) if target is not None else policy
                            log = logs / f"{tag}__{label}__t{t}.log"
                            cmd = [str(args.spqr), str(path), "--ordering", spqr_order, "--mode", "reuse",
                                   "--tol", tol_arg, "--threads", str(t), "--repeat", str(args.repeat)]
                            status, out, elapsed = invoke(cmd, t, args.timeout * args.repeat, args.memory_gib, log)
                            metrics, count = summarize(out, "qr", external=True)
                            if status == "ok" and (count != args.repeat or metrics["factor_s"] is None or
                                                    metrics["residual"] is None or metrics["residual"] > 1e-8 or
                                                    metrics["rank"] is None or metrics.get("message") or
                                                    (target is not None and metrics["absolute_rank_tolerance"] != target)):
                                status = "validation_error"
                            record(case, label, t, status, **metrics, wall_s=elapsed, log=str(log), **attrs)
    print(f"BENCHMARK_COMPLETE results={args.output / 'results.csv'}", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--solver", choices=("qr", "llt", "ldlt"), default="qr")
    p.add_argument("--set", choices=TIERS, default="quick")
    p.add_argument("--matrix", action="append", default=[], help="Explicit matrix group/name; repeatable")
    p.add_argument("--threads", nargs="+", type=int, default=[1, 16])
    p.add_argument("--orderings", nargs="+", choices=ORDERINGS + ("natural",))
    p.add_argument("--repeat", type=int, default=3)
    p.add_argument("--leaf", type=int, default=128)
    p.add_argument("--supernode", type=int, default=96)
    p.add_argument("--max-gflops", type=float, default=150)
    p.add_argument("--timeout", type=float, default=30, help="Preflight limit; numeric process gets repeat times this budget")
    p.add_argument("--memory-gib", type=float, default=12, help="Virtual address space per child; 0 disables")
    p.add_argument("--cache", type=Path, default=ROOT / "benchmark/suitesparse")
    p.add_argument("--base-url", default=BASE_URL)
    p.add_argument("--binary", type=Path, default=ROOT / "build/native-omp/mfsolve")
    p.add_argument("--spqr", type=Path, help="Optional external spqr_bench executable")
    p.add_argument("--spqr-tol", nargs="+", choices=("default", "none", "same"), default=["default"],
                   help="same = exact absolute FEMF rank tolerance; multiple reference policies allowed")
    p.add_argument("--spqr-orderings", nargs="+", choices=("default", "colamd", "amd", "metis", "best"),
                   default=["default"])
    p.add_argument("--verify-qr", action="store_true", help="Probe AP=QR and Q orthogonality outside timings")
    p.add_argument("--static-pivots", action="store_true", help="Legacy fixed-order numeric path, for comparison")
    p.add_argument("--local-pivot-quality", type=float, help="Non-root QR pivot norm floor relative to original column norm; default 0.01")
    p.add_argument("--rank-tolerance", type=float, help="Override relative numerical QR rank threshold")
    p.add_argument("--output", type=Path, default=ROOT / "benchmark/results" / time.strftime("suitesparse-%Y%m%d-%H%M%S"))
    p.add_argument("--offline", action="store_true")
    p.add_argument("--download-only", action="store_true")
    p.add_argument("--list", action="store_true")
    a = p.parse_args()
    if min(a.threads + [a.repeat, a.leaf, a.supernode]) < 1:
        p.error("positive threads, repeat, leaf and supernode required")
    if not all(math.isfinite(x) for x in (a.max_gflops, a.timeout, a.memory_gib)) or min(a.max_gflops, a.timeout) <= 0 or a.memory_gib < 0:
        p.error("invalid resource limit")
    if a.solver != "qr" and (a.spqr or a.verify_qr or a.static_pivots or a.rank_tolerance is not None or a.local_pivot_quality is not None or set(a.orderings or []) - {"nd", "natural"}):
        p.error("QR-specific options are QR only")
    if a.rank_tolerance is not None and (not math.isfinite(a.rank_tolerance) or a.rank_tolerance < 0):
        p.error("rank tolerance must be nonnegative and finite")
    if a.local_pivot_quality is not None and (not math.isfinite(a.local_pivot_quality) or not 0 <= a.local_pivot_quality <= 1 or a.static_pivots):
        p.error("local pivot quality must be in [0,1] and requires rank-revealing QR")
    if a.spqr and a.static_pivots and "same" in a.spqr_tol:
        p.error("the static QR path has no equivalent numerical solve rank threshold")
    if len(set(a.spqr_tol)) != len(a.spqr_tol) or len(set(a.spqr_orderings)) != len(a.spqr_orderings):
        p.error("duplicate SPQR policies or orderings")
    for key in ("binary", "spqr", "cache", "output"):
        if getattr(a, key) is not None:
            setattr(a, key, getattr(a, key).resolve())
    cases = read_cases(a.solver, a.set, a.matrix)
    if a.list:
        for case in cases:
            print(case["matrix"], case["rows"], case["cols"], case["nnz"], case["category"])
        print(f"MATRICES={len(cases)}")
    elif a.download_only:
        errors = 0
        for case in cases:
            try:
                print(get_matrix(case, a.cache, a.base_url, a.offline), flush=True)
            except Exception as exc:
                print(f"DOWNLOAD_ERROR {case['matrix']}: {exc}", file=sys.stderr, flush=True)
                errors += 1
        return int(errors > 0)
    else:
        if not a.binary.is_file() or (a.spqr and not a.spqr.is_file()):
            p.error("benchmark binary missing: compile first")
        benchmark(a, cases)
    return 0


if __name__ == "__main__":
    sys.exit(main())
