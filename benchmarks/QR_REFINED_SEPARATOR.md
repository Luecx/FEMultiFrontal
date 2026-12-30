# Refined implicit-graph QR partitioner

Experimental QR-only ordering `nd-ccolamd-refined`, based on
`opt/qr-nd-ccolamd`. The current QR default remains COLAMD; plain ND and
the original hybrid remain unchanged. No LLT/LDLT or numeric changes.

The algorithm works on local column/row incidence lists, not explicit
column cliques or A^T A:

- Detect disconnected components and recurse independently.
- Explore up to six deterministic BFS seeds (including peripheral sweeps).
- Score possible separator levels using separator fraction, capped
  structural degree weights, estimated work imbalance/serial separator
  cost and coupled-row incidence weights. Require nontrivial balanced
  interiors; stop and make a leaf group if no feasible separator exists.
- Refine up to three candidate cuts by up to two local sweeps: move a
  separator vertex into an interior, promoting all opposite-side
  neighbours if necessary. Accept only strictly improving moves.
  Promotions are capped at eight vertices and scans at 4096 incidences
  per attempted move. Verify that no row connects left and right.
- Record interiors before their separator, then perform CCOLAMD on
  the complete original pattern, respecting all constraint groups.

The fixed objective is a **structural proxy**, not the exact QR flop
count or critical-path time. In particular, row weights are capped
at 32 for scoring only; no numerical values or pattern entries are
discarded. Work/span reported by `--front-diagnostics` is calculated
after actual symbolic QR. No explicit normal equations, numerical
dropping, approximate factorization, or external dependencies.

Benchmark with `--supernode-size 96` and the existing default relaxed
amalgamation. Compare ND, COLAMD, original ND-CCOLAMD (leaf 32 or 128)
and the refined version at leaf sizes 32, 128, 512, 2048 and 4096.
Use the same matrices, 1/4/16 threads, and three repeats. QR default
ordering and default leaf size (128) are not changed by the experiment.
