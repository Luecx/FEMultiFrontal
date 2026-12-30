# Experimental QR hybrid ordering (ND + CCOLAMD)

Based on bench/qr-front-sweep. The original LLT/LDLT ordering,
numeric kernels and defaults remain unchanged; QR defaults likewise
remain COLAMD and the 96-column supernode limit with existing relaxed
amalgamation. This branch adds an explicitly selectable QR-only
`--ordering nd-ccolamd`.

The existing QR hypergraph BFS dissection assigns leaf regions and entire
separators to increasing constraint groups (left/right interiors before
their separator). CCOLAMD then orders the **complete CSC pattern** in one
pass, respecting the constraint groups, including boundary information.
It is not a set of independent COLAMD calls on submatrices. No explicit
A^T A graph, numerical normal equations, or approximate factorization is
used. The original CCOLAMD algorithm is embedded under BSD 3-clause
license without external library dependencies. Its constrained postorder
is retained without a further unconstrained postorder.

`--hybrid-leaf-size N` controls the stopping size of recursive partitions
(default 128, only used for NDCCOLAMD). A separator is a single group.
An unsplittable region may exceed the leaf threshold. Plain ND is
unchanged (including its original 32-column leaf threshold). This first
experiment uses the existing BFS separator selection; it does not yet
directly optimize a weighted work/span objective.

Recommended Warp9 sweep: same matrices, 1/4/16 threads, 3 repeats,
plain ND, plain COLAMD, and hybrid leaf sizes 32, 128, 512, 2048, 4096.
Use --front-diagnostics to compare the tree structure and symbolic work.

Known existing numerical limitation: on a sparse full-row-rank wide
fixture (40 x 76, seed 45, 5% density in tests/qr.cpp), the *basic*
fixed-order solve can choose a nearly singular column basis with both
plain ND and the hybrid. The QR reconstruction, orthogonality and
minimum-norm solution are independently tested on this fixture. The
numeric factorization and basic-solve behavior are intentionally not
changed by this ordering experiment.
