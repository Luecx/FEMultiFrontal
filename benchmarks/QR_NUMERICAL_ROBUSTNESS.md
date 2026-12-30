# Experimental numerical rank-revealing multifrontal QR

Base: `benchmark/suitesparse` (96f3f0f). QR-only factorization and diagnostics;
unchanged symbolic ordering, LLT/LDLT paths, existing BLAS kernels and
normal build requirements.

## Numerical factor

The original path accepted any computed nonzero pivot in fixed symbolic
order. It can select a catastrophically ill-conditioned basic column basis.
The experimental default uses dynamic numerical fronts:

* Fronts assemble their original rows and child updates. Only fully summed
  columns (original pivots and delayed child pivots) can become pivots.
* Choose the largest eligible remaining column norm, with stable partial
  norm downdates and a direct confirmation before acceptance. For non-root
  fronts, defer a column if its active norm is at most 1% of its original
  column norm or below the numerical rank cutoff. This is a fixed
  pivot-quality heuristic, not a dropping tolerance or ordering selection.
* Delayed columns and **all** their nonzero residual entries are carried
  to the parent. Identically zero residual columns need not be sent.
  Compression uses the existing blocked Householder/WY kernel.
* Roots accept pivots above the numerical rank threshold, then finish the
  remaining residual factorization without a magnitude tolerance. The
  remaining computed nonzero directions are included in R, not dropped.
* Postorder accepted pivots precede residual pivots and free columns.
  The actual numerical column permutation is `QRFactor::column_order()`
  (original column IDs); `QRSymbolic::order` is the symbolic order only.
  `QRFactor::R()` is in the actual numerical permutation. Q remains
  implicit and square. Basic and minimum-norm solves use the accepted
  rank; minimum norm uses the second sparse QR of R_active^T as before.

Default numerical rank cutoff:
`20 * (m+n) * epsilon(double) * max_j ||A(:,j)||_2`.
`--rank-tolerance R` overrides the relative cutoff; zero explicitly accepts
every computed nonzero direction (not a guarantee of stable solutions).
The complete residual factor is retained regardless of the solve cutoff,
so AP=QR holds to floating point error. A numerical-rank solve uses the
active block; it is not the exact solution for mathematically nonzero
directions below the selected tolerance. The numerical rank is a QR
heuristic, **not an SVD rank certificate**. Ill-conditioned or badly scaled
matrices can give order-dependent ranks. No tuning to catalog ranks.
Legacy fixed-order numeric path remains available as
`--qr-static-pivots` for comparison only (legacy tolerance was diagnostic).

## Testing

`--verify-qr` uses two deterministic probe vectors to check AP=QR and
Q^TQ=I without constructing dense Q, outside factor/solve timings.
Print numerical rank, count of all computed nonzero pivots
(`factorization_rank`, not exact algebraic rank), delayed column count
(including repeated delays), actual maximum numeric front dimensions,
rank threshold, minimum accepted pivot and probe errors.

`benchmark_suitesparse.py --verify-qr` records these in CSV/JSONL.
The static symbolic FLOP/fill estimate does **not** bound dynamic fronts;
the process time and memory limits remain important.

The new robust path currently uses dense front assembly and unblocked
column-pivoting kernels; it loses the original staircase specialization,
blocked pivot panels and transferable child buffers. It is an experiment
for correctness, not a claimed performance improvement. Optimize these
kernels only once the numerical strategy is satisfactory.

Initial local 5-matrix test: all 20 ordering/matrix combinations pass
residual and decomposition probes. lp_bnl2 succeeds, including a direct
minimum norm test. Maragal_5 numerical ranks are 2147–2148 versus the
catalog's 2147; g7jac020 still has ordering-dependent estimates
(4619–4975 versus catalog 4488) despite successful residual/probe checks.
The rank issue is not certified resolved, and catalog ranks are themselves
numerical. Existing LLT/LDLT tests pass and QR unit tests exercise
refactorization, rank deficiency, preservation of tiny nonzero R entries,
inconsistent least squares, basic and minimum-norm solves, and Q/R probes.

## Local pivot-quality experiment

`QROptions::local_pivot_quality` / `--local-pivot-quality Q` is a
dimensionless value in [0,1], default 0.01 (unchanged). At non-root
fronts the exact acceptance test is
`active_norm > max(absolute_rank_tolerance, Q * original_column_norm)`.
At roots it remains `active_norm > absolute_rank_tolerance`.
Zero removes the extra local quality floor only; it does not disable
the numerical rank threshold, full residual factorization or delayed
columns that are necessary for the rank decision.

Run the six fixed values 0, 0.0001, 0.001, 0.005, 0.01, 0.05, using
the same matrix, ordering, thread count and numerical rank tolerance.
For example:

```bash
OUT=benchmark/results/qr-quality-$(date +%Y%m%d-%H%M%S)
for q in 0.01 0 0.0001 0.001 0.005 0.05; do
    python benchmarks/benchmark_suitesparse.py --solver qr --set quick \
        --orderings colamd nd-ccolamd-refined --threads 1 16 --repeat 2 \
        --verify-qr --local-pivot-quality "$q" --output "$OUT-q$q"
done
python benchmarks/analyze_qr_pivot_quality.py "$OUT"-q*/results.csv
```

The runner validates the actual reported quality and records the numeric
rank, absolute rank tolerance, delays (including repeated delays), actual
maximum front dimensions, factor storage, contribution-memory peak, solve
residual and factorization/orthogonality probes. The report compares each
case against 0.01, suppressing speedup for failures or unequal input
checksum/rank/absolute tolerance. Raw timings and ranks remain visible.
An equal cutoff does not force an identical numerical rank, and equal
ranks alone do not prove an equivalent numerical basis. No auto-tuning,
ordering change, entry dropping, LLT/LDLT or BLAS kernel modifications.
