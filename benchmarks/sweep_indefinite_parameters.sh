#!/usr/bin/env bash
# Coarse parameter screening. Confirm winners in a separate ABBA experiment.
set -euo pipefail
ROOT=$(git rev-parse --show-toplevel)
: "${REF:=2d1c0af3ab2d68a47c34ed21edcdec2924232037}"
: "${CPU:=0}"
: "${JOBS:=8}"
: "${ROUNDS:=2}"
: "${REPEAT:=2}"
: "${MATRIX_DIR:=$ROOT/benchmark/indefinite}"
: "${OUT:=$(mktemp -d /tmp/femf-parameter-suite.XXXXXX)}"
mkdir -p "$OUT"
OUT=$(cd "$OUT" && pwd)
scratch=$(mktemp -d /tmp/femf-param-tree.XXXXXX)
cleanup() {
    git -C "$ROOT" worktree remove --force "$scratch/tree" >/dev/null 2>&1 || true
    rm -rf "$scratch"
}
trap cleanup EXIT
git -C "$ROOT" worktree add --detach "$scratch/tree" "$REF"
echo "========== BUILD $(git -C "$scratch/tree" rev-parse HEAD) =========="
if ! make -C "$scratch/tree" -j"$JOBS" WITH_OPENMP=0 all check \
    CXXFLAGS="-O3 -march=native -DNDEBUG -std=c++20" > "$OUT/build.log" 2>&1; then
    tail -n 80 "$OUT/build.log"
    exit 1
fi
echo "PASS: serial build/check"
export OMP_NUM_THREADS=1 OMP_DYNAMIC=FALSE
unset FEMF_LDLT_PROFILE FEMF_ORDER_PROFILE FEMF_LDLT_DISABLE_NORMALIZED_PANELS
bin="$scratch/tree/build/native/mfsolve"
# Reference 64:96 is measured before and after each round.
# Include small panels, small groups, and larger groups independently.
configs=(32:32 96:96 16:32 64:192 32:96 96:192 64:32 32:192 64:64 64:128)
for model in haken bracket_master bracket_master_2 connector_2_quad; do
    matrix="$scratch/$model.mtx"
    if [[ -f "$MATRIX_DIR/$model.mtx.zst" ]]; then
        zstd -dc "$MATRIX_DIR/$model.mtx.zst" > "$matrix"
    else
        cp "$MATRIX_DIR/$model.mtx" "$matrix"
    fi
    taskset -c "$CPU" "$bin" "$matrix" --matrix-type symmetric --ordering nd \
        --threads 1 --ldlt-block-size 64 --ldlt-supernode-size 96 --repeat 1 \
        > "$OUT/$model-warmup.log" 2>&1
    for ((r=1;r<=ROUNDS;r++)); do
        seq=(64:96)
        if ((r%2==1)); then
            seq+=("${configs[@]}")
        else
            for ((j=${#configs[@]}-1;j>=0;j--)); do seq+=("${configs[j]}"); done
        fi
        seq+=(64:96)
        for ((i=0;i<${#seq[@]};i++)); do
            pair=${seq[i]}
            b=${pair%:*}
            s=${pair#*:}
            log="$OUT/$model-$r-$i-$b-$s.log"
            echo "========== $model ROUND $r SLOT $i B=$b S=$s =========="
            if ! taskset -c "$CPU" "$bin" "$matrix" --matrix-type symmetric \
                --ordering nd --threads 1 --ldlt-block-size "$b" \
                --ldlt-supernode-size "$s" --repeat "$REPEAT" > "$log" 2>&1; then
                echo "RUN FAILED" >> "$log"
            fi
            cat "$log"
        done
    done
    rm -f "$matrix"
done
python3 - "$OUT" "$ROUNDS" "$REPEAT" <<'PY'
import pathlib, re, statistics as st, math, sys, csv
root=pathlib.Path(sys.argv[1])
rounds, repeat=map(int,sys.argv[2:])
models=("haken","bracket_master","bracket_master_2","connector_2_quad")
ref=(64,96)
invariants=("rank_estimate","nullity_estimate","inertia_positive","inertia_negative","inertia_zero")
results={}
for model in models:
    groups={}
    for f in root.glob(model+"-*.log"):
        m=re.fullmatch(re.escape(model)+r"-(\d+)-(\d+)-(\d+)-(\d+)\.log",f.name)
        if not m: continue
        r,i,b,s=map(int,m.groups())
        raw=f.read_text()
        trials=[dict(re.findall(r"(\w+)=([^\s]+)",line))
                for line in raw.splitlines() if line.startswith("trial=")]
        ok="RUN FAILED" not in raw and len(trials)==repeat
        def valid(t):
            try:
                return all(math.isfinite(float(t[k])) and float(t[k])>0 for k in ("factor_cpu_s","numeric_cpu_s")) and math.isfinite(float(t["relative_residual"])) and 0<=float(t["relative_residual"])<1e-8
            except (KeyError,ValueError): return False
        ok=ok and all(valid(t) for t in trials)
        groups.setdefault(r,[]).append((i,(b,s),ok,trials))
    assert len(groups)==rounds,(model,"missing rounds")
    rows={}
    expected=None
    for r,runs in sorted(groups.items()):
        runs.sort()
        assert len(runs)==12 and runs[0][1]==runs[-1][1]==ref,(model,r,"incomplete round")
        assert runs[0][2] and runs[-1][2],(model,r,"baseline failed")
        for t in runs[0][3]+runs[-1][3]:
            sig=tuple(t[k] for k in invariants)
            if expected is None: expected=sig
            assert sig==expected,(model,"baseline inertia/rank changed")
        a=st.median(float(t["factor_cpu_s"]) for t in runs[0][3])
        z=st.median(float(t["factor_cpu_s"]) for t in runs[-1][3])
        for i,pair,ok,trials in runs:
            ok=ok and all(tuple(t.get(k) for k in invariants)==expected for t in trials)
            if not ok:
                rows.setdefault(pair,[]).append(None)
                continue
            elapsed=st.median(float(t["factor_cpu_s"]) for t in trials)
            numeric=st.median(float(t["numeric_cpu_s"]) for t in trials)
            baseline=math.exp(math.log(a)+(math.log(z)-math.log(a))*i/runs[-1][0])
            rows.setdefault(pair,[]).append((elapsed,numeric,baseline/elapsed))
    print(f"\n== {model} ==")
    print("block,supernode,factor_cpu_median_s,numeric_cpu_median_s,relative_speedup,status")
    valid_rows=[]
    for pair,vals in rows.items():
        if any(v is None for v in vals):
            results[model,pair]=None
            print(f"{pair[0]},{pair[1]},,,,FAIL")
        else:
            elapsed=st.median(v[0] for v in vals)
            numeric=st.median(v[1] for v in vals)
            speed=st.geometric_mean(v[2] for v in vals)
            results[model,pair]=(elapsed,numeric,speed)
            valid_rows.append((speed,pair,elapsed,numeric))
    for speed,pair,elapsed,numeric in sorted(valid_rows,reverse=True):
        print(f"{pair[0]},{pair[1]},{elapsed:.9f},{numeric:.9f},{speed:.5f},PASS")
print("\n== GLOBAL CONFIGURATIONS ==")
print("block,supernode,geo_speedup,worst_speedup")
global_rows=[]
for pair in sorted({p for _,p in results}):
    vals=[results.get((model,pair)) for model in models]
    if all(v is not None for v in vals):
        speeds=[v[2] for v in vals]
        global_rows.append((st.geometric_mean(speeds),min(speeds),pair))
for geo,worst,pair in sorted(global_rows,reverse=True):
    print(f"{pair[0]},{pair[1]},{geo:.5f},{worst:.5f}")
print("Logs:",root)
PY
