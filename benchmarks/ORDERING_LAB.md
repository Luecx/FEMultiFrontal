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
