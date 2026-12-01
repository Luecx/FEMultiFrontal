#!/usr/bin/env bash
# Identical instrumentation in two detached worktrees; no changes to either commit.
set -euo pipefail
ROOT=$(git rev-parse --show-toplevel)
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
BASE=${BASE:-1a7b5c98808cfe0d53bc44342990fb6f4f070082}
CAND=${CAND:-26c17b73d6c24bff286f6cdfec576f0096679a2b}
CPU=${CPU:-0}
JOBS=${JOBS:-8}
GRID=${GRID:-40}
OUT=${OUT:-$(mktemp -d /tmp/femf-flop-trace.XXXXXX)}
HAKEN=${HAKEN:-"$ROOT/benchmark/indefinite/haken.mtx.zst"}
mkdir -p "$OUT"
OUT=$(cd "$OUT" && pwd)
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
unset FEMF_FLOP_TRACE FEMF_FLOP_DETAIL FEMF_LDLT_PROFILE
cleanup() {
    for v in A B; do git -C "$ROOT" worktree remove --force "$OUT/tree-$v" 2>/dev/null || true; done
}
if [[ -e "$OUT/tree-A" || -e "$OUT/tree-B" ]]; then echo "Use a fresh OUT" >&2; exit 1; fi
trap cleanup EXIT
for v in A B; do
    rev=$BASE
    [[ "$v" == B ]] && rev=$CAND
    tree="$OUT/tree-$v"
    git -C "$ROOT" worktree add --detach "$tree" "$rev"
    python3 "$HERE/inject_trace.py" "$tree"
    (cd "$tree"; make -j"$JOBS" WITH_OPENMP=0 all CXXFLAGS="-O3 -march=native -DNDEBUG -std=c++20") > "$OUT/build-$v.log" 2>&1 || { tail -100 "$OUT/build-$v.log"; exit 1; }
    cp "$tree/build/native/mfsolve" "$OUT/mfsolve-$v"
done
if [[ "$HAKEN" == *.zst ]]; then zstd -dc "$HAKEN" > "$OUT/haken.mtx"; else cp "$HAKEN" "$OUT/haken.mtx"; fi
python3 - "$OUT/spd.mtx" "$GRID" <<'PY'
import sys
n=int(sys.argv[2])
N=n**3
with open(sys.argv[1],"w") as f:
    f.write("%%MatrixMarket matrix coordinate real symmetric\n")
    f.write(f"{N} {N} {N+3*(n-1)*n*n}\n")
    for z in range(n):
        for y in range(n):
            for x in range(n):
                i=1+x+n*y+n*n*z
                f.write(f"{i} {i} 6\n")
                if x: f.write(f"{i} {i-1} -1\n")
                if y: f.write(f"{i} {i-n} -1\n")
                if z: f.write(f"{i} {i-n*n} -1\n")
PY
run() {
    local v=$1 matrix=$2 mode=$3 name=$4 detail=$5
    local args=(--matrix-type "$mode" --ordering nd --threads 1 --repeat 1)
    if [[ "$mode" == spd ]]; then args+=(--update-block 128); else args+=(--ldlt-block-size 64 --ldlt-supernode-size 96); fi
    local file="$OUT/$matrix-$mode-$name-$v"
    rm -f "$file.csv"
    echo "RUN $matrix $mode $name $v"
    if [[ "$detail" == 1 ]]; then
        FEMF_FLOP_TRACE="$file.csv" FEMF_FLOP_DETAIL=1 taskset -c "$CPU" "$OUT/mfsolve-$v" "$OUT/$matrix.mtx" "${args[@]}" > "$file.log" 2>&1
    else
        FEMF_FLOP_TRACE="$file.csv" taskset -c "$CPU" "$OUT/mfsolve-$v" "$OUT/$matrix.mtx" "${args[@]}" > "$file.log" 2>&1
    fi
    grep '^trial=' "$file.log"
}
for case in 'haken symmetric' 'spd symmetric' 'spd spd'; do
    read -r matrix mode <<< "$case"
    i=0
    for v in A B B A; do
        i=$((i+1))
        run "$v" "$matrix" "$mode" "total-$i" 0
    done
    for v in A B; do run "$v" "$matrix" "$mode" detail 1; done
done
python3 "$HERE/summarize_trace.py" "$OUT" | tee "$OUT/summary.txt"
echo "Output: $OUT"
