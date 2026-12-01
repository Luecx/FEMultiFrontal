#!/usr/bin/env python3
"""Inject phase boundaries into a detached diagnostic worktree."""
import sys
from pathlib import Path
import shutil
tree=Path(sys.argv[1])
shutil.copyfile(Path(__file__).with_name("phase_trace.h"),tree/"src/phase_trace.h")

def load(name):
    return (tree/"src"/name).read_text()
def save(name,s):
    (tree/"src"/name).write_text('#include "phase_trace.h"\n'+s)
def replace(s,old,new,expected=1):
    if s.count(old)!=expected:
        raise RuntimeError(f"Expected {expected} markers, found {s.count(old)}: {old!r}")
    return s.replace(old,new)
def before(s,marker,phase,expected=1):
    # Marker includes indentation; exact occurrence required.
    return replace(s,marker,marker[:len(marker)-len(marker.lstrip(" "))]+f"phase_trace::finish(phase_trace::{phase});\n"+marker,expected)

s=load("pivot_driver.cpp")
s=replace(s,"        const auto begin = Clock::now();\n        const double cpu_begin","        phase_trace::Session trace(threads);\n        trace.start();\n        const auto begin = Clock::now();\n        const double cpu_begin")
s=replace(s,"        const auto factored = Clock::now();","        const auto factored = Clock::now();\n        trace.stop();")
s=replace(s,"        const auto solved = Clock::now();","        const auto solved = Clock::now();\n        trace.emit(trial);")
save("pivot_driver.cpp",s)
s=load("main.cpp")
s=replace(s,"            const auto factor_start = Clock::now();","            mf::phase_trace::Session trace(thread_counts[thread_index]);\n            trace.start();\n            const auto factor_start = Clock::now();")
s=replace(s,"            const auto factor_end = Clock::now();","            const auto factor_end = Clock::now();\n            trace.stop();")
s=replace(s,"            const auto solve_end  = Clock::now();","            const auto solve_end  = Clock::now();\n            trace.emit(trial);")
save("main.cpp",s)

# Reuse LLT's already disjoint phase boundaries, even when the ordinary
# wall-time profiler is disabled. No additional read in total-only runs.
s=load("factor.cpp")
s=replace(s,"    auto finish_phase = [&](ProfilePhase phase) {",
"""    auto finish_phase = [&](ProfilePhase phase) {
        if (phase_trace::current) {
            switch(phase) {
                case Memory: phase_trace::finish(phase_trace::Memory); break;
                case Assembly: phase_trace::finish(phase_trace::Assembly); break;
                case PivotCorrection: phase_trace::finish(phase_trace::TRSM); break;
                case Elimination: phase_trace::finish(phase_trace::Elimination); break;
                case SchurUpdate: phase_trace::finish(phase_trace::Schur); break;
                default: phase_trace::finish(phase_trace::Other); break;
            }
        }""")
save("factor.cpp",s)

# LDLT: tag the contiguous interval ending at each boundary. No nested
# accounting, no resetting counters in kernels, no double-counted cycles.
s=load("blocked_ldlt.cpp")
for marker,phase in [
    ("        const auto started = profile ?", "Other"),
    ("        const auto row_union_started = profile ?", "FrontPrepare"),
    ("        // Check the assembled row union", "RowUnion"),
    ("            const auto zero_started = profile ?", "FrontPrepare"),
    ("            if (profile) {\n                front_zero_s[owner]", "FrontZero"),
    ("        const auto position_map_started = profile ?", "FrontPrepare"),
    ("        auto locate = [&](int id)", "PositionMap"),
    ("        const auto original_started = profile ?", "FrontPrepare"),
    ("        const auto extend_started = profile ?", "OriginalAssembly"),
    ("        if (profile) {\n            extend_add_s[owner]", "ExtendAdd"),
    ("        const auto setup_started = profile ?", "Other"),
    ("        auto raw_current = [&](int r,int c)", "FrontSetup"),
    ("            const auto t = profile ? Clock::now() : Clock::time_point{};", "Other"),
    ("            if (shared_schur) {\n                dense::rank_k_subtract_normalized", "TrialAllocate"),
    ("            if (profile) {\n                schur_s[owner]", "Schur"),
    ("                const auto started_trial = profile ?", "Other"),
    ("                    if (active.back()-active.front()+1==m)", "TrialAllocate"),
    ("                    bool valid=dense::factor_normalized_panel", "PanelExtract"),
    ("                    if (valid) {\n                        // Each completed column", "PanelFactor"),
    ("                    if (valid) {\n                        ++normalized_accepted", "Threshold"),
    ("                        const auto schur_started=profile ?", "FactorStore"),
    ("                        if (profile) {\n                            schur_s[owner]", "Schur"),
    ("            const auto cache_refresh_started = profile ?", "Other"),
    ("            if (profile) {\n                cache_refresh_s[owner]", "CacheRefresh"),
    ("            const auto search_started = profile ?", "Other"),
    ("            if (profile) {\n                search_s[owner]", "PivotSearch"),
    ("            const auto panel_build_started = profile ?", "Other"),
    ("            panel.rank += count;", "ScalarPanel"),
    ("            const auto bookkeeping_started = profile ?", "Other"),
    ("            if (profile) {\n                pivot_bookkeeping_s[owner] +=\n                    std::chrono::duration<double>(Clock::now()-bookkeeping_started)", "Bookkeeping"),
    ("            const auto cache_apply_started = profile ?", "Other"),
    ("            if (profile) {\n                cache_apply_s[owner]", "CacheApply"),
    ("            const auto record_started = profile ?", "Other"),
    ("            if (profile) {\n                pivot_bookkeeping_s[owner] +=\n                    std::chrono::duration<double>(Clock::now()-record_started)", "Bookkeeping"),
    ("        const auto contribution_started = profile ?", "Other"),
    ("                const auto move_started = profile ?", "Contribution"),
    ("                if (profile) {\n                    contribution_move_s[owner]", "ContributionMove"),
    ("                const auto copy_started = profile ?", "Contribution"),
    ("                if (profile) {\n                    contribution_copy_s[owner]", "ContributionCopy"),
    ("        if (profile) {\n            contribution_s[owner]", "Contribution"),
    ("    const auto finalize_started = profile ?", "Other"),
    ("    if (profile) {\n        const double factor_pack_s", "Finalize"),
]:
    s=before(s,marker,phase)
save("blocked_ldlt.cpp",s)
