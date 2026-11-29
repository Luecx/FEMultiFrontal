#!/usr/bin/env python3
"""Paired LDLT A/B benchmark within one binary: legacy vs new front fast paths.

Example:
  python3 benchmarks/ldlt.py /data/haken.mtx.zst \
      --binary build/native-omp/mfsolve --threads 4 --rounds 6 --cpu 90

Decompression, MatrixMarket loading, ND ordering and symbolic analysis are
excluded from factor_s and factor_cpu_s by mfsolve. CPU time is user + system
CPU time of the factorization only, summed over solver threads. Wall time is
also reported. Auto selects CPU time for one thread and wall time otherwise.
All runs use identical input, compiler,
ordering, thread count, numerical thresholds and executable.
"""
import argparse
import os
import re
import statistics
import subprocess
import tempfile
from pathlib import Path

LEGACY = (
    "--ldlt-legacy-pivot-order",
    "--ldlt-no-tiled-schur",
    "--ldlt-no-pivot-cache",
    "--ldlt-no-relaxed-supernodes",
)
TUNED_SWITCHES = (
    "pivot-major-cache-refresh",
    "simd-cache-apply",
    "segmented-extend-add",
    "signed-batch-panels",
    "signed-batch-skip-diagonal-cache",
    "signed-batch-simd-rectangle",
    "signed-batch-register-blocking",
    "signed-batch-simd-columns",
)
METRIC = re.compile(r"\b(\w+)=([^\s]+)")

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("matrix", type=Path, help="MatrixMarket .mtx or .mtx.zst")
    parser.add_argument("--binary", default="build/native/mfsolve")
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--metric", choices=("auto", "cpu", "wall"), default="auto",
                        help="Timing for medians/MAD/speedup (auto: CPU for one thread, wall for multiple)")
    parser.add_argument("--rounds", type=int, default=6)
    parser.add_argument("--warmups", type=int, default=1)
    parser.add_argument("--block-size", type=int, default=64)
    parser.add_argument("--supernode-size", type=int, help="Override the solver's default maximum supernode width")
    parser.add_argument("--ablations", action="store_true", help="Compare PR23 baseline with the pivot-cache-only candidate")
    parser.add_argument("--indexed-ablation", action="store_true",
                        help="Compare current production Schur kernel with new packed-indexed kernel")
    parser.add_argument("--pivot-major-cache-ablation", action="store_true",
                        help="Compare scalar per-entry cache rebuild with pivot-major SIMD refresh")
    parser.add_argument("--simd-cache-apply-ablation", action="store_true",
                        help="Compare SIMD vs scalar cache row updates on top of pivot-major cache refresh")
    parser.add_argument("--signed-batch-simd-columns-ablation", action="store_true",
                        help="Compare scalar and packed SIMD pivot-column evaluation")
    parser.add_argument("--signed-batch-register-blocking-ablation", action="store_true",
                        help="Compare 1x4 and 4x4 signed batch AVX2 kernels")
    parser.add_argument("--signed-batch-simd-rectangle-ablation", action="store_true",
                        help="Compare signed batch rectangular updates with and without explicit AVX2/FMA")
    parser.add_argument("--signed-batch-skip-diagonal-ablation", action="store_true",
                        help="Compare signed batches with and without redundant diagonal cache updates")
    parser.add_argument("--signed-batch-ablation", action="store_true",
                        help="Compare merged-main cache path with signed threshold batch panels")
    parser.add_argument("--memory-ablation", choices=("huge", "pool", "both", "arena", "arena-huge", "arena-small", "arena-pages"),
                        help="Measure memory policies; arena-pages compares 4 KiB advice against 2 MiB advice within the arena")
    parser.add_argument("--blocked-batch-ablation", type=int, choices=(4, 8, 16, 32),
                        help="Compare rank-one batch against the selected subpanel width")
    parser.add_argument("--signed-batch-width", type=int, default=63)
    parser.add_argument("--segmented-extend-add-ablation", action="store_true",
                        help="Compare segmented vs scalar child-to-parent extend-add on top of both cache optimizations")
    parser.add_argument("--contribution-copy-ablation", action="store_true",
                        help="Compare exact original contribution compaction with optimized packed row copies")
    parser.add_argument("--front-prepare-ablation", action="store_true",
                        help="Compare original concatenation/sort versus sorted-union front construction")
    parser.add_argument("--ordering", choices=("nd", "natural"), default="nd")
    parser.add_argument("--cpu", type=int, help="Optional Linux taskset CPU; leave empty for multi-thread runs")
    parser.add_argument("--pivot-tolerance", type=float, default=0.1)
    parser.add_argument("--rank-tolerance", type=float, default=1e-12)
    args = parser.parse_args()
    if args.threads < 1 or args.rounds < 1 or args.warmups < 0:
        parser.error("threads/rounds must be positive and warmups nonnegative")
    metric = ("cpu" if args.threads == 1 else "wall") if args.metric == "auto" else args.metric
    with tempfile.TemporaryDirectory(prefix="femf-ldlt-ab-") as folder:
        path = args.matrix.resolve()
        if str(path).endswith(".zst"):
            uncompressed = Path(folder) / path.name.removesuffix(".zst")
            with uncompressed.open("wb") as output:
                subprocess.run(["zstd", "-q", "-d", "-c", str(path)], stdout=output, check=True)
            path = uncompressed
        env = dict(os.environ)
        env["OMP_NUM_THREADS"] = str(args.threads)
        env["OPENBLAS_NUM_THREADS"] = "1"
        env["MKL_NUM_THREADS"] = "1"
        env.pop("FEMF_LDLT_PROFILE", None)
        command = [
            str(Path(args.binary).resolve()), str(path),
            "--matrix-type", "symmetric",
            "--ordering", args.ordering,
            "--threads", str(args.threads),
            "--ldlt-block-size", str(args.block_size),
            "--ldlt-signed-batch-width", str(args.signed_batch_width),
            "--pivot-tolerance", str(args.pivot_tolerance),
            "--rank-tolerance", str(args.rank_tolerance),
        ]
        if args.supernode_size is not None:
            command += ["--ldlt-supernode-size", str(args.supernode_size)]
        if args.cpu is not None:
            command = ["taskset", "-c", str(args.cpu)] + command

        if sum((bool(args.memory_ablation), bool(args.blocked_batch_ablation), args.ablations, args.indexed_ablation, args.contribution_copy_ablation,
                args.front_prepare_ablation, args.pivot_major_cache_ablation,
                args.simd_cache_apply_ablation,
                args.segmented_extend_add_ablation, args.signed_batch_ablation,
                args.signed_batch_skip_diagonal_ablation, args.signed_batch_simd_rectangle_ablation, args.signed_batch_register_blocking_ablation, args.signed_batch_simd_columns_ablation)) > 1:
            parser.error("Ablation switches are mutually exclusive")
        variants = (
            {"previous": ("--ldlt-memory-arena", "small"), "candidate": ("--ldlt-memory-arena", "huge")}
            if args.memory_ablation == "arena-pages" else
            {"previous": (), "candidate": ("--ldlt-memory-arena", {"arena": "auto", "arena-huge": "huge", "arena-small": "small"}[args.memory_ablation])}
            if args.memory_ablation in ("arena", "arena-huge", "arena-small") else
            {"previous": (), "candidate": tuple(flag for mode, flag in
                (("huge", "--ldlt-huge-pages"), ("pool", "--ldlt-reuse-front-memory"))
                if args.memory_ablation in (mode, "both"))}
            if args.memory_ablation else
            {"previous": ("--ldlt-signed-batch-subpanel", "1"),
             "candidate": ("--ldlt-signed-batch-subpanel", str(args.blocked_batch_ablation))}
            if args.blocked_batch_ablation else
            {"previous": ("--ldlt-pivot-major-cache-refresh", "--ldlt-simd-cache-apply", "--ldlt-signed-batch-panels", "--ldlt-signed-batch-skip-diagonal-cache", "--ldlt-signed-batch-simd-rectangle", "--ldlt-signed-batch-register-blocking"),
             "candidate": ("--ldlt-pivot-major-cache-refresh", "--ldlt-simd-cache-apply", "--ldlt-signed-batch-panels", "--ldlt-signed-batch-skip-diagonal-cache", "--ldlt-signed-batch-simd-rectangle", "--ldlt-signed-batch-register-blocking", "--ldlt-signed-batch-simd-columns")}
            if args.signed_batch_simd_columns_ablation else
            {"previous": ("--ldlt-pivot-major-cache-refresh", "--ldlt-simd-cache-apply", "--ldlt-signed-batch-panels", "--ldlt-signed-batch-skip-diagonal-cache", "--ldlt-signed-batch-simd-rectangle"),
             "candidate": ("--ldlt-pivot-major-cache-refresh", "--ldlt-simd-cache-apply", "--ldlt-signed-batch-panels", "--ldlt-signed-batch-skip-diagonal-cache", "--ldlt-signed-batch-simd-rectangle", "--ldlt-signed-batch-register-blocking")}
            if args.signed_batch_register_blocking_ablation else
            {"previous": ("--ldlt-pivot-major-cache-refresh", "--ldlt-simd-cache-apply", "--ldlt-signed-batch-panels", "--ldlt-signed-batch-skip-diagonal-cache"),
             "candidate": ("--ldlt-pivot-major-cache-refresh", "--ldlt-simd-cache-apply", "--ldlt-signed-batch-panels", "--ldlt-signed-batch-skip-diagonal-cache", "--ldlt-signed-batch-simd-rectangle")}
            if args.signed_batch_simd_rectangle_ablation else
            {"previous": ("--ldlt-pivot-major-cache-refresh", "--ldlt-simd-cache-apply", "--ldlt-signed-batch-panels"),
             "candidate": ("--ldlt-pivot-major-cache-refresh", "--ldlt-simd-cache-apply", "--ldlt-signed-batch-panels", "--ldlt-signed-batch-skip-diagonal-cache")}
            if args.signed_batch_skip_diagonal_ablation else
            {"previous": ("--ldlt-pivot-major-cache-refresh", "--ldlt-simd-cache-apply"),
             "candidate": ("--ldlt-pivot-major-cache-refresh", "--ldlt-simd-cache-apply", "--ldlt-signed-batch-panels")}
            if args.signed_batch_ablation else
            {"previous": ("--ldlt-pivot-major-cache-refresh", "--ldlt-simd-cache-apply"),
             "candidate": ("--ldlt-pivot-major-cache-refresh", "--ldlt-simd-cache-apply", "--ldlt-segmented-extend-add")}
            if args.segmented_extend_add_ablation else
            {"previous": ("--ldlt-pivot-major-cache-refresh",),
             "candidate": ("--ldlt-pivot-major-cache-refresh", "--ldlt-simd-cache-apply")}
            if args.simd_cache_apply_ablation else
            {"previous": (), "candidate": ("--ldlt-pivot-major-cache-refresh",)}
            if args.pivot_major_cache_ablation else
            {"previous": ("--ldlt-no-fast-front-prepare",), "candidate": ()}
            if args.front_prepare_ablation else
            {"previous": ("--ldlt-no-fast-contribution-copy",), "candidate": ()}
            if args.contribution_copy_ablation else
            {"previous": ("--ldlt-no-indexed-schur",), "candidate": ()}
            if args.indexed_ablation else
            {"previous": ("--ldlt-no-pivot-cache",), "candidate": ()}
            if args.ablations else
            {"legacy": LEGACY, "candidate": ()}
        )
        labels = list(variants)
        # Explicitly reconstruct the predecessor for incremental ablations.
        # The indexed kernel, copy and front-preparation ablations instead
        # hold the production tuning fixed in both runs.
        isolate_tuned_switches = any((
            args.ablations, args.pivot_major_cache_ablation, args.simd_cache_apply_ablation,
            args.segmented_extend_add_ablation, args.signed_batch_ablation,
            args.signed_batch_skip_diagonal_ablation, args.signed_batch_simd_rectangle_ablation,
            args.signed_batch_register_blocking_ablation, args.signed_batch_simd_columns_ablation,
        ))

        batch_diagnostics = {}

        def measure(label):
            flags = variants[label]
            if isolate_tuned_switches:
                flags += ("--ldlt-signed-batch-subpanel", "1")
            if isolate_tuned_switches or label == "legacy":
                flags += tuple(
                    "--ldlt-no-" + switch for switch in TUNED_SWITCHES
                    if "--ldlt-" + switch not in flags
                )
            completed = subprocess.run(
                command + list(flags), check=True, capture_output=True,
                text=True, env=env,
            )
            trial = next((line for line in completed.stdout.splitlines()
                         if line.startswith("trial=1 ")), None)
            if trial is None:
                raise RuntimeError("Missing trial metrics: "+completed.stdout[-2000:])
            data = dict(METRIC.findall(trial))
            if (args.memory_ablation or args.blocked_batch_ablation or args.signed_batch_skip_diagonal_ablation or args.signed_batch_simd_rectangle_ablation
                    or args.signed_batch_register_blocking_ablation or args.signed_batch_simd_columns_ablation):
                summary = next((line for line in completed.stdout.splitlines()
                                if "signed_batch_skipped_diagonal_updates=" in line), "")
                metrics = dict(METRIC.findall(summary))
                diagnostics = {key: metrics[key] for key in (
                    "ldlt_memory_arena", "arena_page_mode", "arena_allocations", "arena_reuse_hits",
                    "arena_reused_bytes", "arena_mapped_bytes", "arena_peak_mapped_bytes", "arena_live_bytes",
                    "arena_page_hints_accepted",
                    "ldlt_huge_pages", "huge_page_hints_accepted", "anonymous_huge_pages_kib",
                    "ldlt_reuse_front_memory", "front_pool_hits", "front_pool_reused_bytes", "front_pool_peak_bytes",
                    "signed_batch_attempts", "signed_batch_pivots", "signed_batch_subpanel", "signed_batch_blocked_entries",
                    "signed_batch_skipped_diagonal_updates", "signed_batch_simd_entries",
                    "signed_batch_register_block_entries", "signed_batch_simd_column_entries") if key in metrics}
                if args.memory_ablation and args.memory_ablation.startswith("arena"):
                    mode = args.memory_ablation
                    expected = ("small" if label == "previous" else "huge") if mode == "arena-pages" else (None if label == "previous" else {"arena":"auto", "arena-huge":"huge", "arena-small":"small"}[mode])
                    if int(metrics.get("ldlt_memory_arena", "-1")) != int(expected is not None) or (expected is not None and metrics.get("arena_page_mode") != expected):
                        raise RuntimeError("Wrong arena policy: " + summary)
                if args.blocked_batch_ablation:
                    expected_width = 1 if label == "previous" else args.blocked_batch_ablation
                    if int(metrics.get("signed_batch_subpanel", "0")) != expected_width:
                        raise RuntimeError("Wrong signed batch subpanel: " + summary)
                if diagnostics and label not in batch_diagnostics:
                    batch_diagnostics[label] = diagnostics
            wall = float(data["factor_s"])
            if "factor_cpu_s" not in data and metric == "cpu":
                raise RuntimeError("CPU timing missing; rebuild mfsolve from current main (or explicitly use --metric wall)")
            cpu = float(data.get("factor_cpu_s", "nan"))
            factor = cpu if metric == "cpu" else wall
            residual = float(data["relative_residual"])
            if not (0 < factor < float("inf") and 0 < wall < float("inf") and residual <= 1e-8):
                raise RuntimeError("Invalid factor time or residual: "+trial)
            return (factor, wall, cpu), {name: data[name] for name in (
                "rank_estimate", "nullity_estimate",
                "inertia_positive", "inertia_negative", "inertia_zero"
            ) if name in data}

        print(f"matrix={args.matrix} threads={args.threads} block_size={args.block_size} ordering={args.ordering}")
        print(f"rounds={args.rounds} warmups={args.warmups} executable={args.binary} timing_metric={metric}", flush=True)
        reference = None
        for i in range(args.warmups):
            for label in labels:
                _, state = measure(label)
                if reference is None:
                    reference = state
                if state != reference:
                    raise RuntimeError(f"Rank/inertia mismatch in warmup: {state} != {reference}")
        observations = {label: [] for label in labels}
        wall_observations = {label: [] for label in labels}
        cpu_observations = {label: [] for label in labels}
        for i in range(args.rounds):
            for label in (labels if i%2 == 0 else list(reversed(labels))):
                (seconds, wall, cpu), state = measure(label)
                if reference is None:
                    reference = state
                if state != reference:
                    raise RuntimeError(f"Rank/inertia mismatch: {label}: {state} != {reference}")
                observations[label].append(seconds)
                wall_observations[label].append(wall)
                cpu_observations[label].append(cpu)
                print(f"round={i+1} variant={label} factor_s={seconds:.9f} factor_wall_s={wall:.9f} factor_cpu_s={cpu:.9f}",flush=True)
        medians = {label: statistics.median(values) for label, values in observations.items()}
        for label, values in observations.items():
            median = medians[label]
            mad = statistics.median(abs(x-median) for x in values)
            print(f"{label}_median_s={median:.9f} {label}_MAD_s={mad:.9f} "
                  f"{label}_wall_median_s={statistics.median(wall_observations[label]):.9f} "
                  f"{label}_cpu_median_s={statistics.median(cpu_observations[label]):.9f}")
        baseline = "previous" if any((args.memory_ablation, args.blocked_batch_ablation, args.ablations, args.indexed_ablation,
                                     args.contribution_copy_ablation,
                                     args.front_prepare_ablation,
                                     args.pivot_major_cache_ablation,
                                     args.simd_cache_apply_ablation,
                                     args.segmented_extend_add_ablation,
                                     args.signed_batch_ablation, args.signed_batch_skip_diagonal_ablation,
                                     args.signed_batch_simd_rectangle_ablation,
                                     args.signed_batch_register_blocking_ablation,
                                     args.signed_batch_simd_columns_ablation)) else "legacy"
        print(f"speedup={medians[baseline]/medians['candidate']:.5f}x rank_and_inertia={reference}")
        for label, diagnostics in batch_diagnostics.items():
            print(f"variant={label} " + " ".join(
                f"{key}={value}" for key, value in diagnostics.items()))

if __name__ == "__main__":
    main()
