#!/usr/bin/env bash
# Compare preparation only, preserving exact ordering and fill fingerprints.
set -euo pipefail
ROOT=$(git rev-parse --show-toplevel)
: "${BASE:=9687064d09c0974d5ca542caefa4ec03db649af8}"
: "${CAND:=07373d0dcec49669c2f42a56f5a3bee5a55aa1a4}"
: "${CPU:=0}"
: "${JOBS:=8}"
: "${ROUNDS:=2}"
: "${MATRIX_DIR:=$ROOT/benchmark/indefinite}"
: "${OUT:=$(mktemp -d /tmp/femf-symbolic.XXXXXX)}"
mkdir -p "$OUT"
OUT=$(cd "$OUT" && pwd)
scratch=$(mktemp -d /tmp/femf-symbolic-trees.XXXXXX)
cleanup() {
    for v in A B; do
        git -C "$ROOT" worktree remove --force "$scratch/$v" >/dev/null 2>&1 || true
    done
    rm -rf "$scratch"
}
trap cleanup EXIT
git -C "$ROOT" worktree add --detach "$scratch/A" "$BASE"
git -C "$ROOT" worktree add --detach "$scratch/B" "$CAND"
for v in A B; do
    echo "========== BUILD AND CHECK $v =========="
    if ! make -C "$scratch/$v" -j"$JOBS" WITH_OPENMP=0 all check \
            CXXFLAGS="-O3 -march=native -DNDEBUG -std=c++20" > "$OUT/build-$v.log" 2>&1; then
        tail -n 80 "$OUT/build-$v.log"
        exit 1
    fi
    echo "PASS: serial build/check $v"
done
export OMP_NUM_THREADS=1 OMP_DYNAMIC=FALSE
for model in haken bracket_master bracket_master_2 connector_2_quad; do
    src="$MATRIX_DIR/$model.mtx.zst"
    matrix="$scratch/$model.mtx"
    if [[ -f "$src" ]]; then
        zstd -dc "$src" > "$matrix"
    elif [[ -f "$MATRIX_DIR/$model.mtx" ]]; then
        cp "$MATRIX_DIR/$model.mtx" "$matrix"
    else
        echo "Missing matrix: $src" >&2
        exit 1
    fi
    for v in A B; do
        taskset -c "$CPU" "$scratch/$v/build/native/mfsolve" "$matrix" \
            --matrix-type symmetric --ordering nd --threads 1 --analyze-only \
            > "$OUT/$model-warmup-$v.log"
    done
    for ((r=1;r<=ROUNDS;r++)); do
        sequence=(A B B A)
        if ((r%2==0)); then sequence=(B A A B); fi
        for i in 0 1 2 3; do
            v=${sequence[i]}
            echo "========== $model ROUND $r SLOT $i $v =========="
            taskset -c "$CPU" "$scratch/$v/build/native/mfsolve" "$matrix" \
                --matrix-type symmetric --ordering nd --threads 1 --analyze-only \
                | tee "$OUT/$model-$r-$i-$v.log"
        done
    done
    rm -f "$matrix"
done
python3 - "$OUT" <<'PY'
import pathlib, re, statistics, math, sys
root=pathlib.Path(sys.argv[1])
keys=("graph_build_s","ordering_s","matrix_permute_s","permuted_graph_s","symbolic_s","preparation_s")
for model in ("haken","bracket_master","bracket_master_2","connector_2_quad"):
    runs=[]
    for f in root.glob(model+"-*.log"):
        m=re.fullmatch(re.escape(model)+r"-(\d+)-(\d+)-([AB])\.log", f.name)
        if not m:
            continue
        data=dict(re.findall(r"(\w+)=([^\s]+)",f.read_text()))
        runs.append((int(m[1]),int(m[2]),m[3],data))
    runs.sort()
    assert runs and len(runs)%4==0, (model,"missing runs")
    hashes={r[3]["preparation_hash"] for r in runs}
    assert len(hashes)==1, (model,"STRUCTURAL REGRESSION",hashes)
    print(f"\n== {model}: STRUCTURE PASS hash={next(iter(hashes))} runs={len(runs)} ==")
    print("phase,A_median_s,B_median_s,paired_speedup")
    for k in keys:
        aa=[float(d[k]) for _,_,v,d in runs if v=="A"]
        bb=[float(d[k]) for _,_,v,d in runs if v=="B"]
        ratios=[]
        for a,b in zip(runs[::2],runs[1::2]):
            assert a[2]!=b[2]
            x,y=(a,b) if a[2]=="A" else (b,a)
            u,w=float(x[3][k]),float(y[3][k])
            if u>0 and w>0:
                ratios.append(u/w)
        speed=math.exp(statistics.mean(map(math.log,ratios))) if ratios else float("nan")
        print(f"{k},{statistics.median(aa):.9f},{statistics.median(bb):.9f},{speed:.5f}")
print("\nLogs:",root)
PY
