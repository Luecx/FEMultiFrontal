#!/usr/bin/env bash
# Confirm parameter choices on one binary with balanced adjacent pairs.
set -euo pipefail
ROOT=$(git rev-parse --show-toplevel)
: "${REF:=2d1c0af3ab2d68a47c34ed21edcdec2924232037}"
: "${CPU:=0}"
: "${JOBS:=8}"
: "${ROUNDS:=2}"
: "${REPEAT:=2}"
: "${MATRIX_DIR:=$ROOT/benchmark/indefinite}"
: "${OUT:=$(mktemp -d /tmp/femf-parameter-confirm.XXXXXX)}"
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
# A is the incumbent. B uses smaller groups, C larger groups,
# D is the strongest remaining global alternative from screening.
for model in haken bracket_master bracket_master_2 connector_2_quad; do
    matrix="$scratch/$model.mtx"
    if [[ -f "$MATRIX_DIR/$model.mtx.zst" ]]; then
        zstd -dc "$MATRIX_DIR/$model.mtx.zst" > "$matrix"
    else
        cp "$MATRIX_DIR/$model.mtx" "$matrix"
    fi
    run() {
        local v="$1" b=64 sn=96
        case "$v" in
            A) ;;
            B) sn=32 ;;
            C) sn=192 ;;
            D) b=96; sn=192 ;;
            *) return 1 ;;
        esac
        taskset -c "$CPU" "$bin" "$matrix" --matrix-type symmetric --ordering nd \
            --threads 1 --ldlt-block-size "$b" --ldlt-supernode-size "$sn" --repeat "$REPEAT"
    }
    for v in A B C D; do
        run "$v" > "$OUT/$model-warmup-$v.log" 2>&1
    done
    for ((r=1;r<=ROUNDS;r++)); do
        candidates=(B C D)
        if ((r%2==0)); then candidates=(D C B); fi
        for c in "${candidates[@]}"; do
            seq=(A "$c" "$c" A)
            if ((r%2==0)); then seq=("$c" A A "$c"); fi
            for i in 0 1 2 3; do
                v=${seq[i]}
                echo "========== $model ROUND $r PAIR $c SLOT $i $v =========="
                run "$v" 2>&1 | tee "$OUT/$model-$r-$c-$i-$v.log"
            done
        done
    done
    rm -f "$matrix"
done
python3 - "$OUT" "$ROUNDS" "$REPEAT" <<'PY'
import pathlib, re, statistics as st, math, sys
root=pathlib.Path(sys.argv[1])
rounds, repeat=map(int,sys.argv[2:])
models=("haken","bracket_master","bracket_master_2","connector_2_quad")
invariants=("rank_estimate","nullity_estimate","inertia_positive","inertia_negative","inertia_zero")
results={}
for model in models:
    groups={c:[] for c in "BCD"}
    signatures=set()
    residuals=[]
    for f in root.glob(model+"-*.log"):
        m=re.fullmatch(re.escape(model)+r"-(\d+)-([BCD])-(\d+)-([ABCD])\.log",f.name)
        if not m: continue
        r,c,i,v=m.groups()
        trials=[dict(re.findall(r"(\w+)=([^\s]+)",line))
                for line in f.read_text().splitlines() if line.startswith("trial=")]
        assert len(trials)==repeat,(f,"missing trials")
        for t in trials:
            signatures.add(tuple(t[k] for k in invariants))
            residuals.append(float(t["relative_residual"]))
            assert all(math.isfinite(float(t[k])) and float(t[k])>0 for k in ("factor_cpu_s","numeric_cpu_s"))
        groups[c].append((int(r),int(i),v,st.median(float(t["factor_cpu_s"]) for t in trials),st.median(float(t["numeric_cpu_s"]) for t in trials)))
    assert len(signatures)==1,(model,"rank/inertia mismatch",signatures)
    assert len(residuals)==12*rounds*repeat and all(math.isfinite(x) and 0<=x<1e-8 for x in residuals)
    print(f"\n== {model}: NUMERICAL PASS ==")
    print("config,A_factor_s,candidate_factor_s,paired_factor_speedup,paired_numeric_speedup,min_factor_pair,max_factor_pair")
    for c,runs in groups.items():
        runs.sort()
        assert len(runs)==4*rounds
        a=[x[3] for x in runs if x[2]=="A"]
        b=[x[3] for x in runs if x[2]==c]
        ratios=[]; numeric=[]
        for x,y in zip(runs[::2],runs[1::2]):
            assert x[0]==y[0] and {x[2],y[2]}=={"A",c}
            u,v=(x,y) if x[2]=="A" else (y,x)
            ratios.append(u[3]/v[3])
            numeric.append(u[4]/v[4])
        speed=st.geometric_mean(ratios)
        results[model,c]=speed
        print(f"{c},{st.median(a):.9f},{st.median(b):.9f},{speed:.5f},{st.geometric_mean(numeric):.5f},{min(ratios):.5f},{max(ratios):.5f}")
print("\n== GLOBAL ==")
for c in "BCD":
    speeds=[results[m,c] for m in models]
    print(f"{c}: geo={st.geometric_mean(speeds):.5f} worst={min(speeds):.5f}")
# The policy is fixed before confirmation, not selected from these results.
speeds=[results[m,"C" if m=="haken" else "B"] for m in models]
print(f"Screening policy (C/B/B/B): geo={st.geometric_mean(speeds):.5f} worst={min(speeds):.5f}")
print("Logs:",root)
PY
