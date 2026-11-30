# Native ordering lab

No external ordering library. Baseline nd plus ten experiments using the existing
weighted multilevel nested dissection. Each method is also selectable directly
using mfsolve --ordering NAME (SPD and pivoted driver).

| Name | Change relative to nd |
|---|---|
| nd-seed | alternate deterministic random seed |
| nd-leaf48 | smaller MD leaves |
| nd-leaf240 | larger MD leaves |
| nd-search | 24 initial attempts, 6 intermediate trials, 16 FM passes per direction, stall 800 |
| nd-balanced | 53% balance limit, balance tie break |
| nd-loose | 70% balance limit |
| nd-normalized | heavy edge normalized by endpoint weights and degrees |
| nd-exact | exact closed-neighborhood compression only |
| nd-weighted-leaf | estimated scalar Schur work per compressed vertex |
| nd-separator-degree | order separator by original weighted degree proxy |

These are ten ND variants, not ten independent ordering algorithms.
The weighted leaf score assumes a dense supervariable and does not model all
future fill. Separator degree does not compute the filled separator graph.

Run:
```sh
make -j8 WITH_OPENMP=0 all check CXXFLAGS="-O3 -march=native -DNDEBUG -std=c++20 -Wall -Wextra -Wpedantic"
python3 benchmarks/ordering_lab.py /tmp/haken.mtx > ordering_results.csv
cat ordering_results.csv
```

Optional: add --numeric-top 3 --repeat 3 to also factorize the three lowest
symbolic-flop candidates and the baseline. The sweep reports exact scalar
symbolic fill, symbolic work estimate, maximum front and factor storage
estimate (not peak process memory). Pivoting and supernode amalgamation can
change numerical work. Ordering time includes graph construction in the
pivot driver. Matrix is reloaded for each method, but loading is excluded from
the reported graph ordering and symbolic times. The benchmark is serial and
pinned. No change to production defaults is intended.

## Leaf sweep and symbolic multifrontal model

Run `python3 benchmarks/ordering_lab.py /tmp/haken.mtx --leaf-sweep --combine > ordering_sweep.csv`.
The model mirrors current blocked LDLT supernode formation, walks symbolic postorder,
merges row sets, simulates inherited buffers and contiguous-tail moves, and counts
Schur FLOPs, panel work proxy, extend-add/copy/zero entries and factor entries.
Assumes all pivots accepted in symbolic order, panels of block_size-1 except tails.
No numerical matrices are allocated by the model. The numerical grouping code is
unchanged; the duplicated grouping rule must stay synchronized. Model cost is
reported separately from ordering/symbolic time. The score is a provisional
weighted sum of normalized work ratios using the supplied haken baseline phase
times, not a fitted model; front and factor entry weights are heuristic.
Use --sort flops to retain original ranking. --numeric-top selects winners by
chosen score, plus nd, and randomizes order of individual numeric runs per round.
Full numerical work may differ through pivot delays, rank deficiency, panel
flushes, and cache effects. No default changes.

## Algorithm experiments

`python3 benchmarks/ordering_lab.py /tmp/haken.mtx --algorithms --sort flops`
compares leaf32, halo-aware fine-level separator selection (two weights),
lookahead over two or three levels, weighted minimum-fill leaves, combined
halo/minfill, and two-level multiway flattening. All are native. Lookahead
scores sampled descendant separators but does not cache or force them in
subsequent recursion. Multiway is a hierarchical four-domain construction,
not a simultaneous k-way partitioner. Minimum-fill ignores halo-halo edges.
The halo score is a heuristic; it is not exact elimination work. The baseline
and existing methods remain unchanged.

The additional nd-local-search starts from nd-leaf32, selects up to six disjoint
elimination-tree subtrees (64..4096 scalar DOFs) ranked by symbolic subtree work,
and tries three native induced-subgraph orderings per region. It reuses the
original permutation slots and accepts only strict improvements of global
symbolic factor_flops. At most 18 full candidate symbolic analyses are performed.
This bounds search effort, not runtime; the reported ordering time includes
these internal analyses. It is an experiment rather than a production default.
