#!/usr/bin/env bash
# Build exact revisions in separate worktrees and compare both symmetric modes.
set -euo pipefail

BASE=${BASE:-b00ffdefabc6273322a0c311e01071429026e279}
CAND=${CAND:-$(git rev-parse HEAD)}
CPU=${CPU:-90}
JOBS=${JOBS:-8}
ROUNDS=${ROUNDS:-3}
GRID=${GRID:-40}
CHECK_OPENMP=${CHECK_OPENMP:-1}
ROOT=$(git rev-parse --show-toplevel)
HAKEN=${HAKEN:-"$ROOT/benchmark/indefinite/haken.mtx.zst"}
OUT=${OUT:-$(mktemp -d /tmp/femf-unified-engine.XXXXXX)}
mkdir -p "$OUT"
OUT=$(cd "$OUT" && pwd)
if [[ ! -f "$HAKEN" ]]; then
    echo "Missing haken matrix: $HAKEN" >&2
    exit 1
fi

git -C "$ROOT" fetch origin
A_TREE="$OUT/tree-A"
B_TREE="$OUT/tree-B"
if [[ -e "$A_TREE" || -e "$B_TREE" ]]; then
    echo "Output worktree paths already exist; choose a fresh OUT" >&2
    exit 1
fi
cleanup() {
    git -C "$ROOT" worktree remove --force "$A_TREE" 2>/dev/null || true
    git -C "$ROOT" worktree remove --force "$B_TREE" 2>/dev/null || true
}
trap cleanup EXIT

git -C "$ROOT" worktree add --detach "$A_TREE" "$BASE"
git -C "$ROOT" worktree add --detach "$B_TREE" "$CAND"

unset FEMF_LDLT_DISABLE_NORMALIZED_PANELS
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
FLAGS="-O3 -march=native -DNDEBUG -std=c++20"

build() {
    local variant="$1" tree="$2"
    echo "========== BUILD $variant =========="
    git -C "$tree" rev-parse HEAD > "$OUT/commit-$variant.txt"
    (
        cd "$tree"
        make clean
        make -j"$JOBS" WITH_OPENMP=0 all check CXXFLAGS="$FLAGS"
    ) 2>&1 | tee "$OUT/build-$variant.log"
    cp "$tree/build/native/mfsolve" "$OUT/mfsolve-$variant"
}

build A "$A_TREE"
build B "$B_TREE"

if [[ "$CHECK_OPENMP" == 1 ]]; then
    echo "========== OPENMP REGRESSION B =========="
    (
        cd "$B_TREE"
        make clean
        OMP_NUM_THREADS=4 make -j"$JOBS" WITH_OPENMP=1 all check CXXFLAGS="$FLAGS -fopenmp"
    ) 2>&1 | tee "$OUT/build-B-openmp.log"
fi

echo "========== PREPARE MATRICES =========="
if [[ "$HAKEN" == *.zst ]]; then
    zstd -dc "$HAKEN" > "$OUT/haken.mtx"
else
    cp "$HAKEN" "$OUT/haken.mtx"
fi

# Reproducible 3D Dirichlet Poisson SPD problem.
python3 - "$OUT/spd.mtx" "$GRID" <<'PY'
import sys
n = int(sys.argv[2])
assert n >= 2
N = n**3
with open(sys.argv[1], "w") as f:
    f.write("%%MatrixMarket matrix coordinate real symmetric\n")
    f.write(f"{N} {N} {N + 3*(n-1)*n*n}\n")
    for z in range(n):
        for y in range(n):
            for x in range(n):
                i = 1 + x + n*y + n*n*z
                f.write(f"{i} {i} 6\n")
                if x:
                    f.write(f"{i} {i-1} -1\n")
                if y:
                    f.write(f"{i} {i-n} -1\n")
                if z:
                    f.write(f"{i} {i-n*n} -1\n")
PY

run() {
    local variant="$1" matrix="$2" mode="$3"
    local bin="$OUT/mfsolve-$variant"
    local args=(--matrix-type "$mode" --ordering nd --threads 1 --repeat 1)
    if [[ "$mode" == spd ]]; then
        args+=(--update-block 128)
    else
        args+=(--ldlt-block-size 64 --ldlt-supernode-size 96
               --ldlt-signed-batch-width 63 --ldlt-signed-batch-subpanel 8)
    fi
    FEMF_LDLT_PROFILE=1 taskset -c "$CPU" "$bin" "$OUT/$matrix.mtx" "${args[@]}"
}

echo "========== WARMUPS =========="
for variant in A B; do
    run "$variant" haken symmetric > "$OUT/warmup-$variant-haken.log" 2>&1
    run "$variant" spd spd > "$OUT/warmup-$variant-llt.log" 2>&1
    run "$variant" spd symmetric > "$OUT/warmup-$variant-ldlt.log" 2>&1
done

{
    index=0
    bench() {
        local variant="$1" matrix="$2" mode="$3"
        index=$((index+1))
        echo "========== RUN $index $variant $matrix $mode =========="
        run "$variant" "$matrix" "$mode"
    }
    for ((round=1;round<=ROUNDS;round++)); do
        # Same balanced ABBA/BAAB sequence for each problem. Interleave
        # the two SPD solver modes to reduce drift in the LLT/LDLT ratio.
        for variant in A B B A B A A B; do
            bench "$variant" haken symmetric
        done
        for variant in A B B A B A A B; do
            if [[ "$variant" == A ]]; then
                bench A spd spd
                bench A spd symmetric
            else
                bench B spd symmetric
                bench B spd spd
            fi
        done
    done
} 2>&1 | tee "$OUT/benchmark.log"

python3 - "$OUT" "$ROUNDS" <<'PY'
import sys, re, csv, math, statistics as st
from pathlib import Path
out = Path(sys.argv[1])
rounds = int(sys.argv[2])
runs = []
current = None
for line in (out / "benchmark.log").read_text().splitlines():
    match = re.search(r"RUN (\d+) ([AB]) (\w+) (\w+)", line)
    if match:
        current = dict(run=int(match[1]), variant=match[2],
                       matrix=match[3], mode=match[4])
        runs.append(current)
        continue
    if current is None:
        continue
    if line.startswith(("trial=", "FEMF_LDLT_PROFILE", "ldlt_block_size=")):
        for k, v in re.findall(r"(\w+)=([-+]?\d+(?:\.\d*)?(?:[eE][-+]?\d+)?)", line):
            current[k] = float(v)
assert len(runs) == 24*rounds, "Incomplete benchmark"
assert all("factor_s" in r and "relative_residual" in r for r in runs)

def med(rows, key):
    return st.median(r[key] for r in rows)

def mad(rows, key):
    center = med(rows, key)
    return st.median(abs(r[key]-center) for r in rows)

passed = True
groups = {}
for matrix, mode in [("haken","symmetric"),("spd","spd"),("spd","symmetric")]:
    case = [r for r in runs if r["matrix"]==matrix and r["mode"]==mode]
    A = [r for r in case if r["variant"]=="A"]
    B = [r for r in case if r["variant"]=="B"]
    assert len(A)==len(B)==4*rounds
    groups[(matrix,mode)] = (A,B)
    print(f"\n========== {matrix} / {mode} ==========")
    print(f"{'Metric':<28}{'A median':>12}{'B median':>12}{'Speedup':>12}{'A MAD':>12}{'B MAD':>12}")
    for key in ["factor_s","factor_cpu_s","solve_s","solve_cpu_s","numeric_total_s",
                "schur_s","panel_build_s","assembly_s","cache_refresh_s",
                "cache_apply_s","contribution_s","factor_pack_s"]:
        if not all(key in r for r in case):
            continue
        a,b = med(A,key),med(B,key)
        ratio = a/b if b>0 else math.nan
        print(f"{key:<28}{a:12.5f}{b:12.5f}{ratio:11.4f}x{mad(A,key):12.5f}{mad(B,key):12.5f}")
    metric = "factor_cpu_s" if all("factor_cpu_s" in r for r in case) else "factor_s"
    pairs = []
    for x,y in zip(case[::2],case[1::2]):
        assert x["variant"] != y["variant"]
        a,b = (x,y) if x["variant"]=="A" else (y,x)
        pairs.append(a[metric]/b[metric])
    print(f"Paired median ({metric}): {st.median(pairs):.5f}x")
    print(f"Paired geommean: {st.geometric_mean(pairs):.5f}x")
    for key in ["normalized_attempts","normalized_accepted","normalized_pivots",
                "signed_batch_pivots","normalized_schur_flops",
                "rank_estimate","nullity_estimate","inertia_positive",
                "inertia_negative","inertia_zero","pivots_2x2","delayed_candidates"]:
        if not all(key in r for r in case):
            continue
        a,b={r[key] for r in A},{r[key] for r in B}
        print(f"{key:<28} A={a} B={b}")
        if key in {"rank_estimate","nullity_estimate","inertia_positive","inertia_negative","inertia_zero"}:
            passed &= len(a)==1 and a==b
    for name,rows in [("A",A),("B",B)]:
        residuals=[r["relative_residual"] for r in rows]
        passed &= all(math.isfinite(x) and x<1e-8 for x in residuals)
        print(f"Max residual {name}: {max(residuals):.6e}")

print("\n========== SPD LDLT / LLT FACTORIZATION RATIO ==========")
for i,name in enumerate(["A","B"]):
    chol=groups[("spd","spd")][i]
    ldlt=groups[("spd","symmetric")][i]
    print(f"{name}: {med(ldlt,'factor_s')/med(chol,'factor_s'):.4f}x (wall-time medians)")

fields=["run","variant","matrix","mode"]+sorted(
    set().union(*(r.keys() for r in runs))-{"run","variant","matrix","mode"})
with (out/"results.csv").open("w") as f:
    writer=csv.DictWriter(f,fieldnames=fields)
    writer.writeheader()
    writer.writerows(runs)
print("\nNumerical regression:", "PASS" if passed else "FAIL")
print("Output:",out)
sys.exit(0 if passed else 1)
PY
