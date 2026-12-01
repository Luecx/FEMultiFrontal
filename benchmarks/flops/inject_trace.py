#!/usr/bin/env python3
"""Inject the identical diagnostic instrumentation into either solver revision."""
import sys
from pathlib import Path
import shutil

tree = Path(sys.argv[1])
shutil.copyfile(Path(__file__).with_name("solver_trace.h"), tree / "src/solver_trace.h")

def patch(name, replacements):
    path = tree / "src" / name
    s = path.read_text()
    for old, new in replacements:
        if s.count(old) != 1:
            raise RuntimeError(f"{name}: expected exactly one marker: {old!r}")
        s = s.replace(old, new)
    path.write_text('#include "solver_trace.h"\n' + s)

patch("pivot_driver.cpp", [
    ("        const auto begin = Clock::now();\n        const double cpu_begin", 
     "        flop_trace::Session trace(threads);\n        trace.start();\n        const auto begin = Clock::now();\n        const double cpu_begin"),
    ("        const auto factored = Clock::now();", 
     "        const auto factored = Clock::now();\n        trace.stop();"),
    ("        const auto solved = Clock::now();", 
     "        const auto solved = Clock::now();\n        trace.emit(trial);"),
])
patch("main.cpp", [
    ("            const auto factor_start = Clock::now();",
     "            mf::flop_trace::Session trace(thread_counts[thread_index]);\n            trace.start();\n            const auto factor_start = Clock::now();"),
    ("            const auto factor_end = Clock::now();",
     "            const auto factor_end = Clock::now();\n            trace.stop();"),
    ("            const auto solve_end  = Clock::now();",
     "            const auto solve_end  = Clock::now();\n            trace.emit(trial);"),
])
patch("dense.cpp", [
    ("void rank_k_subtract(int n, int k, const double* const* columns, double* packed, int origin) {",
     "void rank_k_subtract(int n, int k, const double* const* columns, double* packed, int origin) {\n    flop_trace::Scope trace(\"llt_direct\",n,k,origin,0,columns);"),
])
patch("dense_schur.cpp", [
    ("    rank_k_subtract_packed6_impl<false>(n,k,columns,packed,origin,scratch,nullptr);",
     "    flop_trace::Scope trace(\"llt_packed6\",n,k,origin,0,columns);\n    rank_k_subtract_packed6_impl<false>(n,k,columns,packed,origin,scratch,nullptr);"),
    ("    rank_k_subtract_packed6_impl<true>(n,k,columns,packed,origin,scratch,signs);",
     "    flop_trace::Scope trace(\"ldlt_normalized\",n,k,origin,0,columns);\n    rank_k_subtract_packed6_impl<true>(n,k,columns,packed,origin,scratch,signs);"),
])
patch("ldlt_indexed_schur.cpp", [
    ("    if (rank <= 0 || active.empty()) { return; }",
     "    flop_trace::Scope trace(\"ldlt_indexed\",static_cast<int>(active.size()),rank,origin,dim);\n    if (rank <= 0 || active.empty()) { return; }"),
])
# In the padded variant the physical stride is a panel member rather than
# a function argument. Preserve the existing numerical code in either case.
path = tree / "src/blocked_ldlt.cpp"
s = path.read_text()
if "int pitch = 0;" in s:
    pitch = "panel.pitch"
else:
    pitch = "dim"
patch("blocked_ldlt.cpp", [
    ("\n    if (panel.rank == 0) { return; }",
     f"\n    flop_trace::Scope trace(\"ldlt_small\",static_cast<int>(active.size()),panel.rank,origin,{pitch});\n    if (panel.rank == 0) {{ return; }}"),
])
