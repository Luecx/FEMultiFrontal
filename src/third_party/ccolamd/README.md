# Embedded CCOLAMD

Upstream: [SuiteSparse v5.13.0 / CCOLAMD](https://github.com/DrTimothyAldenDavis/SuiteSparse/tree/v5.13.0/CCOLAMD).
BSD 3-clause, see LICENSE.txt. Copyright notices retained.

As for the embedded COLAMD, this is built using the 64-bit index mode,
without SuiteSparse_config or installed libraries. The local configuration
uses standard fixed-width C integers and prefixes all exported symbols.
The C source only receives small portability and diagnostic fixes
(unsigned hash type, format argument and fall-through comment).
The ordering algorithm is the upstream implementation.
