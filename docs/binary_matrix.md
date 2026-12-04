# FEMF binary CSC, version 1

Use the `.femf` extension. The CLI detects the eight-byte magic, not the extension.
All integers and IEEE-754 binary64 values are little-endian. Version 1 uses
zero-based CSC, square matrices, sorted unique rows, finite values, and may
preserve explicit zeros. Current implementation requires a little-endian
64-bit host with 32-bit int. The format is not a dump of C++ objects.

| Offset | Type | Meaning |
|---|---|---|
| 0 | 8 bytes | FEMFCSC followed by NUL |
| 8 | uint32 | Version = 1 |
| 12 | uint32 | Kind: 1 symmetric lower, 2 full general |
| 16 | uint64 | Matrix dimension n |
| 24 | uint64 | Stored entries nnz |
| 32 | uint64[n+1] | Column pointers |
| 32+8(n+1) | int32[nnz] | Row indices |
| 32+8(n+1)+4nnz | float64[nnz] | Numerical values |

File length is exactly 32+8(n+1)+12nnz bytes. Import validates shape, pointers,
rows, kind, and finiteness; no sorting, summing or decimal parsing is performed.
Lower storage expands when read by GeneralMatrix; full general storage is
rejected by Matrix (no implicit symmetrization). No ordering, scaling,
symbolic or numeric factor state is persisted.

Conversion:

    mfsolve input.mtx --convert output.femf --matrix-type symmetric
    mfsolve input.mtx --convert output.femf --matrix-type general
    mfsolve output.femf --matrix-type symmetric --repeat 5

The fast parallel benchmark accepts a persistent --cache directory and
--convert-only to prepare passing LDLT inputs from summary.csv. Add
--all-exported to include A/K/KT exports not yet benchmarked; nonsymmetric
operators receive a separate full-CSC cache entry. It publishes
complete converted files atomically and invalidates cache entries when source
metadata changes. Binary files do not replace the original compressed inputs.
