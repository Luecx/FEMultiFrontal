# Embedded COLAMD (QR ordering only)

Upstream: Timothy A. Davis et al., COLAMD 2.9.6, distributed in
[SuiteSparse v5.13.0](https://github.com/DrTimothyAldenDavis/SuiteSparse/tree/v5.13.0/COLAMD).
BSD 3-clause; see LICENSE.txt. Source and copyright notices are retained.

The C implementation is compiled in its 64-bit index configuration as a
normal FEMF object. The private configuration header replaces the upstream
SuiteSparse_config dependency with standard C integer and I/O definitions
and prefixes all compiled public symbols. Small portability fixes in the C
source use a fixed-width unsigned hash type and correct diagnostic format
strings for 64-bit integers. No scoring, supercolumn, absorption, or
workspace algorithms are changed.

The C++ adapter in src/qr_colamd.cpp uses only the CSC sparsity pattern,
matching CHOLMOD's standard dense-row and dense-column settings; the QR
symbolic path then performs the deterministic unweighted column-etree
postorder. Dense row/column filtering applies to ordering heuristics only:
all actual matrix entries are retained for symbolic and numerical QR.
The LLT and LDLT orderings, numerical code, and block parameters are
unchanged. No SuiteSparse headers, installed libraries, or downloads are
required to build or run FEMF.
