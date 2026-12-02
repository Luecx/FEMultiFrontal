#!/usr/bin/env bash
# Compare four symmetric indefinite cases with paired CPU-time measurements.
set -euo pipefail
ROOT=$(git rev-parse --show-toplevel)
: "${BASE:=bcc207663021850cb1edffae841cf09ae898baf5}"
: "${CAND:=8d5ed8288d5500107b4c04d6ae77d745f9dffc73}"
: "${CPU:=0}"
: "${JOBS:=8}"
: "${ROUNDS:=4}"
: "${PROFILE:=0}"
: "${MATRIX_DIR:=$ROOT/benchmark/indefinite}"
: "${OUT:=$(mktemp -d /tmp/femf-numeric.XXXXXX)}"
mkdir -p "$OUT"
OUT=$(cd "$OUT" && pwd)
scratch=$(mktemp -d /tmp/femf-numeric-trees.XXXXXX)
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
unset FEMF_ORDER_PROFILE FEMF_LDLT_PROFILE FEMF_LDLT_ADAPTIVE_FRONT FEMF_LDLT_ADAPTIVE_RATIO
if [[ "$PROFILE" == 1 ]]; then export FEMF_LDLT_PROFILE=1; fi
echo "BASE=$BASE CAND=$CAND candidate_cutoff=768 PROFILE=$PROFILE"
run() {
    local v="$1" matrix="$2" cutoff=0
    if [[ "$v" == B ]]; then cutoff=768; fi
    FEMF_LDLT_ADAPTIVE_FRONT="$cutoff" taskset -c "$CPU" "$scratch/$v/build/native/mfsolve" "$matrix" \
        --matrix-type symmetric --ordering nd --threads 1 --ldlt-block-size 64 --ldlt-supernode-size 96 --repeat 1
}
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
        run "$v" "$matrix" > "$OUT/$model-warmup-$v.log" 2>&1
    done
    for ((r=1;r<=ROUNDS;r++)); do
        sequence=(A B B A)
        if ((r%2==0)); then sequence=(B A A B); fi
        for i in 0 1 2 3; do
            v=${sequence[i]}
            echo "========== $model ROUND $r SLOT $i $v =========="
            run "$v" "$matrix" 2>&1 | tee "$OUT/$model-$r-$i-$v.log"
        done
    done
    rm -f "$matrix"
done
python3 - "$OUT" "$ROUNDS" <<'PY'
import pathlib, re, statistics as st, math, sys
root=pathlib.Path(sys.argv[1])
rounds=int(sys.argv[2])
keys=("factor_cpu_s","factor_s","solve_cpu_s","solve_s","numeric_cpu_s","numeric_total_s","pivot_search_s","assembly_s","panel_build_s","schur_s","front_row_union_s","front_zero_s","extend_add_s","cache_refresh_s","cache_apply_s","contribution_s")
invariants=("rank_estimate","nullity_estimate","inertia_positive","inertia_negative","inertia_zero","symbolic_nnz","symbolic_max_front","symbolic_flops")
counts=("supernodes","blocked_panels","normalized_pivots","delayed_candidates","fallback_searches","fast_pivots","pivots_2x2","max_front")
speeds=[]
for model in ("haken","bracket_master","bracket_master_2","connector_2_quad"):
    runs=[]
    for f in root.glob(model+"-*.log"):
        m=re.fullmatch(re.escape(model)+r"-(\d+)-(\d+)-([AB])\.log",f.name)
        if not m: continue
        d=dict(re.findall(r"(\w+)=([^\s]+)",f.read_text()))
        runs.append((int(m[1]),int(m[2]),m[3],d))
    runs.sort()
    assert len(runs)==4*rounds,(model,"missing runs")
    assert all(math.isfinite(float(d["relative_residual"])) and 0<=float(d["relative_residual"])<1e-8 for _,_,_,d in runs)
    for k in invariants:
        assert len({d[k] for _,_,_,d in runs})==1,(model,k,"regression")
    print(f"\n== {model}: NUMERICAL PASS runs={len(runs)} ==")
    print("count,A_median,B_median")
    for k in counts:
        print(f"{k},{st.median(int(d[k]) for _,_,v,d in runs if v=='A'):g},{st.median(int(d[k]) for _,_,v,d in runs if v=='B'):g}")
    print("phase,A_median_s,B_median_s,paired_speedup,min_pair,max_pair")
    for k in keys:
        if k not in runs[0][3]: continue
        aa=[float(d[k]) for _,_,v,d in runs if v=="A"]
        bb=[float(d[k]) for _,_,v,d in runs if v=="B"]
        ratios=[]
        for a,b in zip(runs[::2],runs[1::2]):
            assert a[2]!=b[2]
            x,y=(a,b) if a[2]=="A" else (b,a)
            u,w=float(x[3][k]),float(y[3][k])
            if u>0 and w>0: ratios.append(u/w)
        speed=st.geometric_mean(ratios) if ratios else float("nan")
        print(f"{k},{st.median(aa):.9f},{st.median(bb):.9f},{speed:.5f},{min(ratios,default=float('nan')):.5f},{max(ratios,default=float('nan')):.5f}")
        if k=="factor_cpu_s": speeds.append(speed)
print(f"\nFactor CPU geometric mean: {st.geometric_mean(speeds):.5f}x")
print(f"Worst case: {min(speeds):.5f}x")
print("Logs:",root)
PY
