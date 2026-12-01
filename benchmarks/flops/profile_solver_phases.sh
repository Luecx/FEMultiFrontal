#!/usr/bin/env bash
# Phase-level PMU diagnosis; source revision remains unchanged.
set -euo pipefail
ROOT=$(git rev-parse --show-toplevel)
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REV=${REV:-1a7b5c98808cfe0d53bc44342990fb6f4f070082}
CPU=${CPU:-0}
JOBS=${JOBS:-8}
GRID=${GRID:-40}
REPEATS=${REPEATS:-1}
EVENTS=${EVENTS:-"compute cache dtlb"}
OUT=${OUT:-$(mktemp -d /tmp/femf-phase-trace.XXXXXX)}
HAKEN=${HAKEN:-"$ROOT/benchmark/indefinite/haken.mtx.zst"}
mkdir -p "$OUT"
OUT=$(cd "$OUT" && pwd)
TREE="$OUT/tree"
if [[ -e "$TREE" ]]; then echo "Use a fresh OUT" >&2; exit 1; fi
trap 'git -C "$ROOT" worktree remove --force "$TREE" 2>/dev/null || true' EXIT
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
unset FEMF_PHASE_TRACE FEMF_PHASE_DETAIL FEMF_LDLT_PROFILE
git -C "$ROOT" worktree add --detach "$TREE" "$REV"
git -C "$TREE" rev-parse HEAD | tee "$OUT/commit.txt"
python3 "$HERE/inject_phase_trace.py" "$TREE"
echo "========== BUILD =========="
(cd "$TREE"; make -j"$JOBS" WITH_OPENMP=0 all CXXFLAGS="-O3 -march=native -DNDEBUG -std=c++20") > "$OUT/build.log" 2>&1 || { tail -100 "$OUT/build.log"; exit 1; }
cp "$TREE/build/native/mfsolve" "$OUT/mfsolve"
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
if command -v perf >/dev/null; then perf list > "$OUT/perf-list.txt" 2>&1 || true; fi
run() {
    local matrix=$1 mode=$2 events=$3 detail=$4 rep=$5
    local args=(--matrix-type "$mode" --ordering nd --threads 1 --repeat 1)
    if [[ "$mode" == spd ]]; then args+=(--update-block 128); else args+=(--ldlt-block-size 64 --ldlt-supernode-size 96); fi
    local tag="$OUT/$matrix-$mode-$events-$detail-$rep"
    echo "RUN $matrix $mode $events $detail $rep"
    local vars=("FEMF_PHASE_TRACE=$tag.csv" "FEMF_PHASE_EVENTS=$events")
    if [[ "$detail" == detail ]]; then vars+=("FEMF_PHASE_DETAIL=1"); fi
    if ! env "${vars[@]}" taskset -c "$CPU" "$OUT/mfsolve" "$OUT/$matrix.mtx" "${args[@]}" > "$tag.log" 2>&1; then
        tail -20 "$tag.log"
        if [[ "$events" != compute ]] && grep -q PMU_UNAVAILABLE "$tag.log"; then
            echo "SKIP: $events unavailable on this machine"
            return 2
        fi
        return 1
    fi
    grep '^trial=' "$tag.log" || return 1
    [[ -s "$tag.csv" ]] || return 1
}
for case in 'haken symmetric' 'spd symmetric' 'spd spd'; do
    read -r matrix mode <<< "$case"
    for events in $EVENTS; do
        for ((r=1;r<=REPEATS;r++)); do
            if run "$matrix" "$mode" "$events" total "$r"; then :; else
                rc=$?; if [[ "$rc" == 2 ]]; then break; else exit "$rc"; fi
            fi
            if run "$matrix" "$mode" "$events" detail "$r"; then :; else
                rc=$?; if [[ "$rc" == 2 ]]; then break; else exit "$rc"; fi
            fi
        done
    done
done
python3 "$HERE/summarize_phase_trace.py" "$OUT" | tee "$OUT/summary.txt"
echo "Output: $OUT"
