/**
 * @file robustness.cpp
 * @brief Independently exercises SPD, threshold LDLT and LU numerical contracts.
 *
 * Dense manufactured operators provide original-system residual and normwise
 * backward-error checks independent of the solver's internal residual gate.
 * Rank-deficient solutions are judged by equations and the declared threshold,
 * not by comparison with a nonunique manufactured solution. This observer does
 * not modify pivot selection, delays, rank tolerances or arithmetic kernels.
 */
#include "factor.h"
#include "pivot_factor.h"
#include "ordering.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

/**
 * Run manufactured numerical cases through the existing public APIs at one and
 * four threads. Capture unsupported/failed cases as reportable failures, without
 * changing solver policy to make tests pass. Report factor and solve time with
 * accuracy, estimated rank, delayed pivots and inertia when applicable.
 */
int main() {
    using Clock = std::chrono::steady_clock;
    auto seconds = [](auto a, auto b) { return std::chrono::duration<double>(b - a).count(); };
    std::cout << std::unitbuf << std::setprecision(12);
    int failures = 0;
    // Keep the reference path and the individual ablations independent of
    // changes to the tuned production switches.
    mf::PivotFactor reference_settings;
    reference_settings.block_size = 32;
    reference_settings.supernode_size = 64;
    reference_settings.pivot_major_cache_refresh = false;
    reference_settings.simd_cache_apply = false;
    reference_settings.segmented_extend_add = false;
    reference_settings.signed_batch_panels = false;
    reference_settings.signed_batch_skip_diagonal_cache = false;
    reference_settings.signed_batch_simd_rectangle = false;
    reference_settings.signed_batch_register_blocking = false;
    reference_settings.signed_batch_simd_columns = false;
    reference_settings.signed_batch_width = 16;
    reference_settings.signed_batch_subpanel = 1;
    std::vector<int> thread_counts{1};
#ifdef _OPENMP
    thread_counts.push_back(4);
#endif
    auto check = [&](const std::string& name, int n, const std::vector<double>& dense,
                     bool symmetric, int expected_rank, bool incompatible = false, bool natural = false) {
        // Build full CSC directly; no symmetrization can hide unsymmetric input
        mf::GeneralMatrix input;
        input.n = n;
        input.ptr.push_back(0);
        for (int c = 0; c < n; ++c) {
            for (int r = 0; r < n; ++r) {
                if (dense[r * n + c] != 0.0) {
                    input.row.push_back(r);
                    input.value.push_back(dense[r * n + c]);
                }
            }
            input.ptr.push_back(input.row.size());
        }
        std::vector<int> order(n);
        if (natural) { std::iota(order.begin(), order.end(), 0); }
        else { order = mf::nested_dissection(input.ordering_graph()); }
        const auto matrix = input.permute(order, order);
        std::vector<double> exact(n);
        for (int i = 0; i < n; ++i) { exact[i] = 1.0 + std::sin(0.7 * i); }
        auto rhs = matrix.multiply(exact);
        if (incompatible) { std::fill(rhs.begin(), rhs.end(), 1.0); }
        for (int threads : thread_counts) {
            const auto symbolic = mf::Symbolic::analyze(matrix.ordering_graph(), threads);
            auto factor = reference_settings;
            factor.kind = symmetric ? mf::PivotFactor::Kind::Symmetric : mf::PivotFactor::Kind::General;
            factor.threads = threads;
            // This fixture is intentionally constructed to force a delayed
            // candidate across a 32-wide supernode boundary. Keep that
            // topology for the targeted delay test.
            if (name == "delayed_across_supernode") {
                factor.supernode_size = 32;
            }
            bool factored_ok = false;
            try {
                const auto begin = Clock::now();
                factor.factorize(matrix, symbolic);
                factored_ok = true;
                const auto factored = Clock::now();
                const auto x = factor.solve(rhs);
                const auto solved = Clock::now();

                // Compute residuals in long double from the original permuted A
                std::vector<long double> ax(n, 0.0L), row_norm(n, 0.0L);
                for (int c = 0; c < n; ++c) {
                    for (auto p = matrix.ptr[c]; p < matrix.ptr[c + 1]; ++p) {
                        ax[matrix.row[p]] += static_cast<long double>(matrix.value[p]) * x[c];
                        row_norm[matrix.row[p]] += std::abs(static_cast<long double>(matrix.value[p]));
                    }
                }
                long double r2 = 0.0L, b2 = 0.0L, rinf = 0.0L, binf = 0.0L, xinf = 0.0L;
                for (int i = 0; i < n; ++i) {
                    const long double r = ax[i] - rhs[i];
                    r2 += r * r; b2 += static_cast<long double>(rhs[i]) * rhs[i];
                    rinf = std::max(rinf, std::abs(r));
                    binf = std::max(binf, std::abs(static_cast<long double>(rhs[i])));
                    xinf = std::max(xinf, std::abs(static_cast<long double>(x[i])));
                }
                const long double anorm = *std::max_element(row_norm.begin(), row_norm.end());
                const double residual = std::sqrt(r2 / std::max(b2, 1e-300L));
                const double backward = rinf / std::max(anorm * xinf + binf, 1e-300L);
                bool pass = !incompatible && factor.rank == expected_rank &&
                                  std::isfinite(residual) && residual < 1e-8 && backward < 1e-8;
                // Paired numerical regression on identical symbolic input:
                // check rank/inertia and independent system residual for all
                // symmetric cases, including 2x2, delays and FE-like grids.
                if (symmetric && !incompatible && threads == 1) {
                    auto legacy = reference_settings;
                    legacy.kind = mf::PivotFactor::Kind::Symmetric;
                    legacy.fast_pivoting = false;
                    legacy.tiled_schur = false;
                    legacy.cached_pivot_rows = false;
                    legacy.relaxed_supernodes = false;
                    legacy.factorize(matrix,symbolic);
                    const auto lx = legacy.solve(rhs);
                    const auto lax = matrix.multiply(lx);
                    long double lr2 = 0.0L, lb2 = 0.0L;
                    for (int k = 0; k < n; ++k) {
                        const long double d = static_cast<long double>(lax[k])-rhs[k];
                        lr2 += d*d;
                        lb2 += static_cast<long double>(rhs[k])*rhs[k];
                    }
                    const double lresidual = std::sqrt(lr2/std::max(lb2,1e-300L));
                    const bool same_inertia = legacy.positive_directions == factor.positive_directions &&
                        legacy.negative_directions == factor.negative_directions &&
                        legacy.rank == factor.rank;
                    if (!same_inertia || !std::isfinite(lresidual) || lresidual > 1e-8) {
                        std::cerr << "legacy/optimized disagreement in " << name
                                  << ": rank=" << legacy.rank << "/" << factor.rank
                                  << " inertia+=" << legacy.positive_directions << "/" << factor.positive_directions
                                  << " inertia-=" << legacy.negative_directions << "/" << factor.negative_directions
                                  << " legacy_residual=" << lresidual << '\n';
                        pass = false;
                    }
                }
                // With an explicitly configured supernode width equal to the
                // active policy (normally 64, forced 32 for the targeted
                // cross-supernode-delay test), reconstruct the same factor
                // bit-for-bit. This guards the C++ API against divergence.
                if (symmetric && !incompatible && threads == 1 && n >= 96) {
                    auto explicitly_matched = reference_settings;
                    explicitly_matched.kind = mf::PivotFactor::Kind::Symmetric;
                    explicitly_matched.supernode_size = factor.supernode_size;
                    explicitly_matched.factorize(matrix,symbolic);
                    bool identical =
                        explicitly_matched.rank == factor.rank &&
                        explicitly_matched.positive_directions == factor.positive_directions &&
                        explicitly_matched.negative_directions == factor.negative_directions &&
                        explicitly_matched.delayed_candidates == factor.delayed_candidates &&
                        explicitly_matched.packed_lower_rows == factor.packed_lower_rows &&
                        explicitly_matched.packed_lower_values == factor.packed_lower_values &&
                        explicitly_matched.packed_blocks.size() == factor.packed_blocks.size();
                    if (identical) {
                        for (std::size_t k=0; k<factor.packed_blocks.size(); ++k) {
                            const auto& a = explicitly_matched.packed_blocks[k];
                            const auto& b = factor.packed_blocks[k];
                            if (a.size != b.size || a.rows != b.rows ||
                                a.diagonal != b.diagonal ||
                                a.lower_begin != b.lower_begin ||
                                a.value_begin != b.value_begin ||
                                a.lower_count != b.lower_count) {
                                identical = false;
                                break;
                            }
                        }
                    }
                    if (!identical) {
                        std::cerr << "Explicit matching supernode size changes factor in "
                                  << name << '\n';
                        pass = false;
                    }
                }
                // Reordering the cache-reconstruction traversal must not
                // change threshold pivot decisions, inertia or residual.
                // Exercise 2x2 pivots, delayed candidates and low-rank
                // matrices with both the scalar and SIMD candidate rebuilds.
                if (symmetric && !incompatible && threads == 1 && n >= 96) {
                    auto pivot_major = reference_settings;
                    pivot_major.kind = mf::PivotFactor::Kind::Symmetric;
                    pivot_major.supernode_size = factor.supernode_size;
                    pivot_major.pivot_major_cache_refresh = true;
                    pivot_major.factorize(matrix,symbolic);
                    const auto x_pivot_major = pivot_major.solve(rhs);
                    const auto ax_pivot_major = matrix.multiply(x_pivot_major);
                    long double diff_squared=0.0L,rhs_squared=0.0L;
                    for(int k=0;k<n;++k) {
                        const long double diff =
                            static_cast<long double>(ax_pivot_major[k])-rhs[k];
                        diff_squared+=diff*diff;
                        rhs_squared+=static_cast<long double>(rhs[k])*rhs[k];
                    }
                    const double res=std::sqrt(
                        diff_squared/std::max(rhs_squared,1e-300L));
                    if (pivot_major.rank != factor.rank ||
                        pivot_major.positive_directions != factor.positive_directions ||
                        pivot_major.negative_directions != factor.negative_directions ||
                        pivot_major.two_by_two_pivots != factor.two_by_two_pivots ||
                        pivot_major.delayed_candidates != factor.delayed_candidates ||
                        !std::isfinite(res) || res >= 1e-8) {
                        std::cerr << "Pivot-major cache refresh diverges in "
                                  << name << " rank=" << pivot_major.rank
                                  << "/" << factor.rank << " pivots2="
                                  << pivot_major.two_by_two_pivots << "/"
                                  << factor.two_by_two_pivots << " delays="
                                  << pivot_major.delayed_candidates << "/"
                                  << factor.delayed_candidates
                                  << " residual=" << res << '\n';
                        pass = false;
                    }
                }
                // SIMD cache-apply is a separate opt-in experiment built
                // on the pivot-major row refresh. Compare all retained
                // numerical contracts, including delayed 2x2 pivots and
                // singular test cases, with an independent original residual.
                if (symmetric && !incompatible && threads == 1 && n >= 96) {
                    auto simd = reference_settings;
                    simd.kind = mf::PivotFactor::Kind::Symmetric;
                    simd.supernode_size = factor.supernode_size;
                    simd.pivot_major_cache_refresh = true;
                    simd.simd_cache_apply = true;
                    simd.factorize(matrix,symbolic);
                    const auto x_simd=simd.solve(rhs);
                    const auto ax_simd=matrix.multiply(x_simd);
                    long double res2=0.0L, rhs2=0.0L;
                    for(int k=0;k<n;++k) {
                        const long double difference=
                            static_cast<long double>(ax_simd[k])-rhs[k];
                        res2+=difference*difference;
                        rhs2+=static_cast<long double>(rhs[k])*rhs[k];
                    }
                    const double simd_res=std::sqrt(res2/std::max(rhs2,1e-300L));
                    if (simd.rank != factor.rank ||
                        simd.positive_directions != factor.positive_directions ||
                        simd.negative_directions != factor.negative_directions ||
                        simd.two_by_two_pivots != factor.two_by_two_pivots ||
                        simd.delayed_candidates != factor.delayed_candidates ||
                        !std::isfinite(simd_res) || simd_res >= 1e-8) {
                        std::cerr << "SIMD cache apply diverges in " << name
                                  << " rank=" << simd.rank << "/" << factor.rank
                                  << " pivots2=" << simd.two_by_two_pivots
                                  << "/" << factor.two_by_two_pivots
                                  << " delays=" << simd.delayed_candidates
                                  << "/" << factor.delayed_candidates
                                  << " residual=" << simd_res << '\n';
                        pass=false;
                    }
                }
                // The optional segmented contribution assembly uses
                // the same 32:64 layout and both cache optimizations.
                // Validate complete factorization across indefinite,
                // delayed-2x2 and singular examples independently.
                if (symmetric && !incompatible && threads == 1 && n >= 96) {
                    auto segment = reference_settings;
                    segment.kind = mf::PivotFactor::Kind::Symmetric;
                    segment.supernode_size = factor.supernode_size;
                    segment.pivot_major_cache_refresh = true;
                    segment.simd_cache_apply = true;
                    segment.segmented_extend_add = true;
                    segment.factorize(matrix,symbolic);
                    const auto x_segment=segment.solve(rhs);
                    const auto ax_segment=matrix.multiply(x_segment);
                    long double diff2=0.0L, b2_segment=0.0L;
                    for(int k=0;k<n;++k) {
                        const long double d=static_cast<long double>(ax_segment[k])-rhs[k];
                        diff2+=d*d;
                        b2_segment+=static_cast<long double>(rhs[k])*rhs[k];
                    }
                    const double res_segment=std::sqrt(diff2/std::max(b2_segment,1e-300L));
                    if (segment.rank != factor.rank ||
                        segment.positive_directions != factor.positive_directions ||
                        segment.negative_directions != factor.negative_directions ||
                        segment.two_by_two_pivots != factor.two_by_two_pivots ||
                        segment.delayed_candidates != factor.delayed_candidates ||
                        !std::isfinite(res_segment) || res_segment >= 1e-8) {
                        std::cerr << "Segmented extend-add disagreement in " << name
                                  << " rank=" << segment.rank << "/" << factor.rank
                                  << " pivots2=" << segment.two_by_two_pivots << "/"
                                  << factor.two_by_two_pivots
                                  << " delayed=" << segment.delayed_candidates << "/"
                                  << factor.delayed_candidates
                                  << " residual=" << res_segment << '\n';
                        pass = false;
                    }
                }

                // Speculative signed 1x1 panel must retain robust fallback,
                // inertia, rank and independent residual on indefinite,
                // 2x2, delayed and singular matrices. Always compare against
                // the unchanged regular solver on identical symbolic input.
                if (symmetric && !incompatible && threads == 1 && n >= 96) {
                    auto batch = reference_settings;
                    batch.kind = mf::PivotFactor::Kind::Symmetric;
                    batch.supernode_size = factor.supernode_size;
                    batch.pivot_major_cache_refresh = true;
                    batch.simd_cache_apply = true;
                    batch.signed_batch_panels = true;
                    batch.signed_batch_width = 16;
                    batch.factorize(matrix,symbolic);
                    const auto bx = batch.solve(rhs);
                    const auto bax = matrix.multiply(bx);
                    long double br2=0.0L,bb2=0.0L;
                    for (int k=0;k<n;++k) {
                        const long double d=static_cast<long double>(bax[k])-rhs[k];
                        br2+=d*d;
                        bb2+=static_cast<long double>(rhs[k])*rhs[k];
                    }
                    const double bres=std::sqrt(br2/std::max(bb2,1e-300L));
                    const bool exercised = name != "signed_batch_dense" ||
                        (batch.signed_batch_attempts>0 && batch.signed_batch_pivots>=4);
                    if (batch.rank != factor.rank ||
                        batch.positive_directions != factor.positive_directions ||
                        batch.negative_directions != factor.negative_directions ||
                        !exercised || !std::isfinite(bres) || bres>=1e-8) {
                        std::cerr << "Signed LDLT batch panel disagreement in "
                                  << name << " rank=" << batch.rank << "/"
                                  << factor.rank << " inertia=("
                                  << batch.positive_directions << ","
                                  << batch.negative_directions << ")/("
                                  << factor.positive_directions << ","
                                  << factor.negative_directions << ")"
                                  << " attempts=" << batch.signed_batch_attempts
                                  << " accepted=" << batch.signed_batch_pivots
                                  << " residual=" << bres << '\n';
                        pass=false;
                    }
                }
                // Cache-elision must also exercise a full numerical panel,
                // not just the original width-16 partial batches. Compare
                // both widths with the incumbent rank/inertia and original
                // residual; a dense signed fixture must really skip work.
                if (symmetric && !incompatible && threads == 1 && n >= 96) {
                    for (int batch_width : {16,31}) {
                        auto skip = reference_settings;
                        skip.kind = mf::PivotFactor::Kind::Symmetric;
                        skip.supernode_size = factor.supernode_size;
                        skip.pivot_major_cache_refresh = true;
                        skip.simd_cache_apply = true;
                        skip.signed_batch_panels = true;
                        skip.signed_batch_width = batch_width;
                        skip.signed_batch_skip_diagonal_cache = true;
                        skip.factorize(matrix,symbolic);
                        const auto sx = skip.solve(rhs);
                        const auto sax = matrix.multiply(sx);
                        long double sr2=0.0L,sb2=0.0L;
                        for (int k=0;k<n;++k) {
                            const long double d=static_cast<long double>(sax[k])-rhs[k];
                            sr2+=d*d;
                            sb2+=static_cast<long double>(rhs[k])*rhs[k];
                        }
                        const double sres=std::sqrt(sr2/std::max(sb2,1e-300L));
                        const bool exercised = name != "signed_batch_dense" ||
                            batch_width != 31 || skip.signed_batch_skipped_diagonal_updates > 0;
                        if (skip.rank != factor.rank ||
                            skip.positive_directions != factor.positive_directions ||
                            skip.negative_directions != factor.negative_directions ||
                            !exercised || !std::isfinite(sres) || sres>=1e-8) {
                            std::cerr << "Signed batch diagonal cache elision disagreement in "
                                      << name << " width=" << batch_width
                                      << " rank=" << skip.rank << "/" << factor.rank
                                      << " inertia=(" << skip.positive_directions << ","
                                      << skip.negative_directions << ")/("
                                      << factor.positive_directions << ","
                                      << factor.negative_directions << ")"
                                      << " skipped=" << skip.signed_batch_skipped_diagonal_updates
                                      << " residual=" << sres << '\n';
                            pass=false;
                        }
                    }
                }
                // Compare the explicit rectangle kernel to the same signed
                // batch algorithm (including diagonal cache elision).
                // Widths exercise vector boundaries and scalar tails.
                if (symmetric && !incompatible && n >= 96) {
                    for (int batch_width : {8,16,31}) {
                        auto reference = reference_settings;
                        auto simd = reference_settings;
                        for (auto* variant : {&reference,&simd}) {
                            variant->kind = mf::PivotFactor::Kind::Symmetric;
                            variant->threads = threads;
                            variant->supernode_size = factor.supernode_size;
                            variant->pivot_major_cache_refresh = true;
                            variant->simd_cache_apply = true;
                            variant->signed_batch_panels = true;
                            variant->signed_batch_width = batch_width;
                            variant->signed_batch_skip_diagonal_cache = true;
                        }
                        simd.signed_batch_simd_rectangle = true;
                        reference.factorize(matrix,symbolic);
                        simd.factorize(matrix,symbolic);
                        const auto sx = simd.solve(rhs);
                        const auto sax = matrix.multiply(sx);
                        long double sr2=0.0L,sb2=0.0L;
                        for (int k=0;k<n;++k) {
                            const long double d=static_cast<long double>(sax[k])-rhs[k];
                            sr2+=d*d;
                            sb2+=static_cast<long double>(rhs[k])*rhs[k];
                        }
                        const double sres=std::sqrt(sr2/std::max(sb2,1e-300L));
                        bool exercised = reference.signed_batch_simd_entries == 0;
#if defined(__AVX2__) && defined(__FMA__)
                        if (name == "signed_batch_dense") {
                            exercised = exercised && simd.signed_batch_simd_entries > 0;
                        }
#else
                        exercised = exercised && simd.signed_batch_simd_entries == 0;
#endif
                        if (simd.rank != reference.rank ||
                            simd.rank != expected_rank ||
                            simd.positive_directions != reference.positive_directions ||
                            simd.negative_directions != reference.negative_directions ||
                            !exercised || !std::isfinite(sres) || sres>=1e-8) {
                            std::cerr << "Signed batch SIMD rectangle disagreement in "
                                      << name << " width=" << batch_width
                                      << " rank=" << simd.rank << "/" << reference.rank
                                      << " inertia=(" << simd.positive_directions << ","
                                      << simd.negative_directions << ")/("
                                      << reference.positive_directions << ","
                                      << reference.negative_directions << ")"
                                      << " simd_entries=" << simd.signed_batch_simd_entries
                                      << " residual=" << sres << '\n';
                            pass=false;
                        }
                    }
                }
                // Register-blocked tiles and 1x4 cleanup use identical
                // per-entry FMA arithmetic. Require matching pivot diagnostics
                // as well as actual 4x4 tile coverage on the dense fixture.
                if (symmetric && !incompatible && n >= 96) {
                    for (int batch_width : {8,16,31}) {
                        auto reference = reference_settings;
                        auto tiled = reference_settings;
                        for (auto* variant : {&reference,&tiled}) {
                            variant->kind = mf::PivotFactor::Kind::Symmetric;
                            variant->threads = threads;
                            variant->supernode_size = factor.supernode_size;
                            variant->pivot_major_cache_refresh = true;
                            variant->simd_cache_apply = true;
                            variant->signed_batch_panels = true;
                            variant->signed_batch_width = batch_width;
                            variant->signed_batch_skip_diagonal_cache = true;
                            variant->signed_batch_simd_rectangle = true;
                        }
                        tiled.signed_batch_register_blocking = true;
                        reference.factorize(matrix,symbolic);
                        tiled.factorize(matrix,symbolic);
                        bool exercised = reference.signed_batch_register_block_entries == 0 &&
                            tiled.signed_batch_simd_entries == reference.signed_batch_simd_entries &&
                            tiled.signed_batch_register_block_entries <= tiled.signed_batch_simd_entries;
#if defined(__AVX2__) && defined(__FMA__)
                        if (name == "signed_batch_dense") {
                            exercised = exercised && tiled.signed_batch_register_block_entries > 0;
                        }
#else
                        exercised = exercised && tiled.signed_batch_register_block_entries == 0;
#endif
                        const auto tx=tiled.solve(rhs);
                        const auto tax=matrix.multiply(tx);
                        long double tr2=0.0L,tb2=0.0L;
                        for (int k=0;k<n;++k) {
                            const long double d=static_cast<long double>(tax[k])-rhs[k];
                            tr2+=d*d;
                            tb2+=static_cast<long double>(rhs[k])*rhs[k];
                        }
                        const double tres=std::sqrt(tr2/std::max(tb2,1e-300L));
                        if (tiled.rank != reference.rank ||
                            tiled.rank != expected_rank ||
                            tiled.positive_directions != reference.positive_directions ||
                            tiled.negative_directions != reference.negative_directions ||
                            tiled.signed_batch_pivots != reference.signed_batch_pivots ||
                            tiled.signed_batch_skipped_diagonal_updates != reference.signed_batch_skipped_diagonal_updates ||
                            !exercised || !std::isfinite(tres) || tres>=1e-8) {
                            std::cerr << "Signed batch 4x4 register blocking disagreement in "
                                      << name << " width=" << batch_width
                                      << " rank=" << tiled.rank << "/" << reference.rank
                                      << " tile_entries=" << tiled.signed_batch_register_block_entries
                                      << " residual=" << tres << '\n';
                            pass=false;
                        }
                    }
                }
                // Packed column SIMD preserves the scalar threshold and signed
                // divisions. Exercise mixed signs, delayed pivots and tails
                // with the same rectangular update kernel on both sides.
                if (symmetric && !incompatible && n >= 96) {
                    for (int batch_width : {8,16,31}) {
                        auto reference = reference_settings;
                        auto tiled = reference_settings;
                        for (auto* variant : {&reference,&tiled}) {
                            variant->kind = mf::PivotFactor::Kind::Symmetric;
                            variant->threads = threads;
                            variant->supernode_size = factor.supernode_size;
                            variant->pivot_major_cache_refresh = true;
                            variant->simd_cache_apply = true;
                            variant->signed_batch_panels = true;
                            variant->signed_batch_width = batch_width;
                            variant->signed_batch_skip_diagonal_cache = true;
                            variant->signed_batch_simd_rectangle = true;
                            variant->signed_batch_register_blocking = true;
                        }
                        tiled.signed_batch_simd_columns = true;
                        reference.factorize(matrix,symbolic);
                        tiled.factorize(matrix,symbolic);
                        bool exercised = reference.signed_batch_simd_column_entries == 0 &&
                            tiled.signed_batch_simd_entries == reference.signed_batch_simd_entries &&
                            tiled.signed_batch_register_block_entries == reference.signed_batch_register_block_entries;
#if defined(__AVX2__) && defined(__FMA__)
                        if (name == "signed_batch_dense") {
                            exercised = exercised && tiled.signed_batch_simd_column_entries > 0;
                        }
#else
                        exercised = exercised && tiled.signed_batch_simd_column_entries == 0;
#endif
                        const auto tx=tiled.solve(rhs);
                        const auto tax=matrix.multiply(tx);
                        long double tr2=0.0L,tb2=0.0L;
                        for (int k=0;k<n;++k) {
                            const long double d=static_cast<long double>(tax[k])-rhs[k];
                            tr2+=d*d;
                            tb2+=static_cast<long double>(rhs[k])*rhs[k];
                        }
                        const double tres=std::sqrt(tr2/std::max(tb2,1e-300L));
                        if (tiled.rank != reference.rank ||
                            tiled.rank != expected_rank ||
                            tiled.positive_directions != reference.positive_directions ||
                            tiled.negative_directions != reference.negative_directions ||
                            tiled.signed_batch_attempts != reference.signed_batch_attempts ||
                            tiled.signed_batch_pivots != reference.signed_batch_pivots ||
                            tiled.signed_batch_skipped_diagonal_updates != reference.signed_batch_skipped_diagonal_updates ||
                            !exercised || !std::isfinite(tres) || tres>=1e-8) {
                            std::cerr << "Signed batch SIMD pivot column disagreement in "
                                      << name << " width=" << batch_width
                                      << " rank=" << tiled.rank << "/" << reference.rank
                                      << " column_entries=" << tiled.signed_batch_simd_column_entries
                                      << " residual=" << tres << '\n';
                            pass=false;
                        }
                    }
                }
                // Production settings, with only the deferred rectangular
                // subpanel width changed. Cover singular, signed, delayed
                // and 2x2 cases; compare independent original-system residuals.
                if (symmetric && !incompatible) {
                    mf::PivotFactor incumbent;
                    incumbent.kind = mf::PivotFactor::Kind::Symmetric;
                    incumbent.signed_batch_subpanel = 1;
                    incumbent.threads = threads;
                    if (name == "delayed_across_supernode") { incumbent.supernode_size=32; }
                    incumbent.factorize(matrix,symbolic);
                    for (int subpanel : {4,8,16}) {
                        mf::PivotFactor candidate;
                        candidate.kind=incumbent.kind;
                        candidate.threads=threads;
                        candidate.supernode_size=incumbent.supernode_size;
                        candidate.signed_batch_subpanel=subpanel;
                        candidate.factorize(matrix,symbolic);
                        const auto ax=matrix.multiply(candidate.solve(rhs));
                        long double r2=0.0L,b2=0.0L;
                        for (int i=0;i<n;++i) {
                            const long double d=static_cast<long double>(ax[i])-rhs[i];
                            r2+=d*d;
                            b2+=static_cast<long double>(rhs[i])*rhs[i];
                        }
                        const double res=std::sqrt(r2/std::max(b2,1e-300L));
                        if (candidate.rank!=incumbent.rank ||
                            candidate.rank!=expected_rank ||
                            candidate.positive_directions!=incumbent.positive_directions ||
                            candidate.negative_directions!=incumbent.negative_directions ||
                            !std::isfinite(res) || res>=1e-8 ||
                            (name=="signed_batch_dense" && candidate.signed_batch_blocked_entries==0)) {
                            std::cerr << "Blocked signed batch disagreement in " << name
                                      << " subpanel=" << subpanel
                                      << " updates=" << candidate.signed_batch_blocked_entries
                                      << " residual=" << res << '\n';
                            pass=false;
                        }
                    }
                }
                if (symmetric && !incompatible && n>=96) {
                    mf::PivotFactor fresh, pooled;
                    fresh.kind=pooled.kind=mf::PivotFactor::Kind::Symmetric;
                    fresh.threads=pooled.threads=threads;
                    pooled.reuse_front_memory=true;
                    pooled.prefer_huge_pages=true;
                    fresh.factorize(matrix,symbolic);
                    pooled.factorize(matrix,symbolic);
                    if (fresh.rank!=pooled.rank ||
                        fresh.positive_directions!=pooled.positive_directions ||
                        fresh.negative_directions!=pooled.negative_directions ||
                        fresh.packed_lower_rows!=pooled.packed_lower_rows ||
                        fresh.packed_lower_values!=pooled.packed_lower_values ||
                        fresh.solve(rhs)!=pooled.solve(rhs) ||
                        (threads!=1 && pooled.front_pool_hits!=0)) {
                        std::cerr << "Front memory policy disagreement in " << name << '\n';
                        pass=false;
                    }
                }
                if (symmetric && !incompatible && threads==1 && n>=96) {
                    mf::PivotFactor reference, candidate;
                    reference.kind=candidate.kind=mf::PivotFactor::Kind::Symmetric;
                    candidate.use_memory_arena=true;
                    reference.factorize(matrix,symbolic);
                    for (int repeat=0;repeat<3;++repeat) {
                        candidate.use_memory_arena=repeat<2;
                        candidate.factorize(matrix,symbolic);
                        if (candidate.rank!=reference.rank ||
                            candidate.positive_directions!=reference.positive_directions ||
                            candidate.negative_directions!=reference.negative_directions ||
                            candidate.packed_lower_rows!=reference.packed_lower_rows ||
                            candidate.packed_lower_values!=reference.packed_lower_values ||
                            candidate.solve(rhs)!=reference.solve(rhs) ||
                            (name=="arena_dense" && repeat==0 && candidate.arena_stats.allocations==0) ||
                            bool(candidate.packed_lower_values.get_allocator().arena)!=(repeat<2)) {
                            std::cerr << "Arena factorization disagreement in " << name << '\n';
                            pass=false;
                        }
                    }
                }
                // Both front row-union and contribution compaction must
                // reconstruct the identical factor, not merely its residual:
                // test them independently on delayed, indefinite and singular
                // operators, while holding every other flag fixed.
                if (symmetric && !incompatible && threads == 1 && n >= 96) {
                  for (int ablation=0; ablation<2; ++ablation) {
                    auto previous = reference_settings;
                    previous.kind = mf::PivotFactor::Kind::Symmetric;
                    previous.supernode_size = factor.supernode_size;
                    previous.fast_contribution_copy = (ablation != 0);
                    previous.fast_front_prepare = (ablation == 0);
                    previous.factorize(matrix,symbolic);
                    const auto px = previous.solve(rhs);
                    const auto pax = matrix.multiply(px);
                    long double pr2=0.0L, pb2=0.0L;
                    for (int k=0; k<n; ++k) {
                        const long double d=static_cast<long double>(pax[k])-rhs[k];
                        pr2+=d*d;
                        pb2+=static_cast<long double>(rhs[k])*rhs[k];
                    }
                    const double pres=std::sqrt(pr2/std::max(pb2,1e-300L));
                    bool metadata_identical =
                        previous.rank == factor.rank &&
                        previous.positive_directions == factor.positive_directions &&
                        previous.negative_directions == factor.negative_directions &&
                        previous.two_by_two_pivots == factor.two_by_two_pivots &&
                        previous.packed_lower_rows == factor.packed_lower_rows &&
                        previous.packed_lower_values == factor.packed_lower_values &&
                        previous.packed_blocks.size() == factor.packed_blocks.size();
                    if (metadata_identical) {
                        for (std::size_t i=0;i<factor.packed_blocks.size();++i) {
                            const auto& a=factor.packed_blocks[i];
                            const auto& b=previous.packed_blocks[i];
                            if (a.size!=b.size || a.rows!=b.rows ||
                                a.diagonal!=b.diagonal ||
                                a.lower_begin!=b.lower_begin ||
                                a.value_begin!=b.value_begin ||
                                a.lower_count!=b.lower_count) {
                                metadata_identical=false;
                                break;
                            }
                        }
                    }
                    if (!metadata_identical || !std::isfinite(pres) || pres>1e-8) {
                        std::cerr << (ablation == 0 ?
                            "Fast contribution copy disagreement in " :
                            "Fast front prepare disagreement in ")
                                  << name << " old_residual=" << pres << '\n';
                        pass=false;
                    }
                  }
                }
                if (name.rfind("forced_2x2",0) == 0 && factor.two_by_two_pivots == 0) { pass = false; }
                // A supernode may eliminate a previously delayed scalar
                // candidate in the same assembled panel instead of passing it
                // to an explicit parent front. Require the same 2x2 pivot, but
                // count only delays that actually cross supernode boundaries.
                if (name.rfind("delayed_2x2",0) == 0 &&
                    (factor.two_by_two_pivots == 0 ||
                     (factor.block_size == 1 && factor.delayed_candidates == 0))) { pass = false; }
                if (name == "delayed_across_supernode" &&
                    (factor.two_by_two_pivots == 0 || factor.delayed_candidates == 0)) { pass = false; }
                if (name == "forced_2x2_dense" &&
                    (factor.positive_directions != n/2 || factor.negative_directions != n/2)) { pass = false; }
                if (name == "dense_null6" && factor.negative_directions != 0) { pass = false; }
                if (!pass) { ++failures; }
                std::cout << "case=" << name << " mode=" << (symmetric ? "ldlt" : "lu")
                          << " threads=" << threads << " status=" << (pass ? "PASS" : "FAIL")
                          << " n=" << n << " rank=" << factor.rank << " expected_rank=" << expected_rank
                          << " pivots2=" << factor.two_by_two_pivots << " delays=" << factor.delayed_candidates
                          << " max_front=" << factor.maximum_front
                          << " factor_s=" << seconds(begin, factored) << " solve_s=" << seconds(factored, solved)
                          << " residual=" << residual << " backward_error=" << backward << '\n';
            } catch (const std::exception& error) {
                const bool expected_rejection = incompatible && factored_ok;
                if (!expected_rejection) { ++failures; }
                std::cout << "case=" << name << " mode=" << (symmetric ? "ldlt" : "lu")
                          << " threads=" << threads << " status=" << (expected_rejection ? "PASS_REJECT" : "FAIL")
                          << " error=" << error.what() << '\n';
            }

            // Compare the fast Cholesky path on the same positive operators
            if (name.find("_spd") != std::string::npos || (symmetric && name.find("grid") == 0)) {
                mf::Matrix lower;
                lower.n = n;
                lower.ptr.push_back(0);
                for (int c = 0; c < n; ++c) {
                    for (auto p = matrix.ptr[c]; p < matrix.ptr[c + 1]; ++p) {
                        if (matrix.row[p] >= c) { lower.row.push_back(matrix.row[p]); lower.value.push_back(matrix.value[p]); }
                    }
                    lower.ptr.push_back(lower.row.size());
                }
                mf::Factor chol;
                chol.threads = threads;
                try {
                    const auto begin = Clock::now();
                    chol.factorize(lower, symbolic);
                    const auto factored = Clock::now();
                    const auto x = chol.solve(symbolic, rhs);
                    const auto solved = Clock::now();
                    const auto ax = matrix.multiply(x);
                    long double r2 = 0.0L, b2 = 0.0L;
                    for (int i = 0; i < n; ++i) {
                        const long double r = static_cast<long double>(ax[i]) - rhs[i];
                        r2 += r * r; b2 += static_cast<long double>(rhs[i]) * rhs[i];
                    }
                    const double residual = std::sqrt(r2 / b2);
                    const bool pass = std::isfinite(residual) && residual < 1e-8;
                    if (!pass) { ++failures; }
                    std::cout << "case=" << name << " mode=chol threads=" << threads << " status=" << (pass ? "PASS" : "FAIL")
                              << " n=" << n << " factor_s=" << seconds(begin, factored)
                              << " solve_s=" << seconds(factored, solved) << " residual=" << residual << '\n';
                } catch (const std::exception& error) {
                    ++failures;
                    std::cout << "case=" << name << " mode=chol threads=" << threads << " status=FAIL error=" << error.what() << '\n';
                }
            }
        }
    };

    // Cursor validation must catch a missing counterpart in either half,
    // as well as a counterpart whose value differs.
    for (const auto& off_diagonal : {std::pair{0.0,1.0}, std::pair{1.0,0.0}, std::pair{1.0,2.0}}) {
        mf::GeneralMatrix input;
        input.n = 2;
        const double a[2][2] = {{4.0,off_diagonal.first},{off_diagonal.second,4.0}};
        input.ptr.push_back(0);
        for (int c = 0; c < 2; ++c) {
            for (int r = 0; r < 2; ++r) {
                if (a[r][c] == 0.0) { continue; }
                input.row.push_back(r);
                input.value.push_back(a[r][c]);
            }
            input.ptr.push_back(input.row.size());
        }
        mf::PivotFactor factor;
        bool rejected = false;
        try {
            factor.factorize(input, mf::Symbolic::analyze(input.ordering_graph()));
        } catch (const std::runtime_error& error) {
            rejected = std::string(error.what()).find("canonical symmetric") != std::string::npos;
        }
        if (!rejected || factor.ready) {
            ++failures;
            std::cerr << "FAIL: LDLT accepted noncanonical symmetric input\n";
        }
    }

    // Finite well-conditioned and ill-conditioned symmetric positive operators
    check("well_spd", 3, {4,-1,0,-1,4,-1,0,-1,4}, true, 3);
    std::vector<double> hilbert(64);
    for (int r = 0; r < 8; ++r) { for (int c = 0; c < 8; ++c) { hilbert[r * 8 + c] = 1.0 / (r + c + 1.0); } }
    check("hilbert8_spd", 8, hilbert, true, 8);
    check("scaled_spd", 3, {1e-16,0,0,0,1,0,0,0,1e16}, true, 3);
    check("indefinite_diagonal", 3, {2,0,0,0,-3,0,0,0,1}, true, 3);
    check("forced_2x2", 2, {0,1,1,0}, true, 2);
    check("delayed_2x2", 4, {0,0,1,0,0,0,0,2,1,0,0,0.2,0,2,0.2,0}, true, 4);
    check("singular_laplacian", 3, {1,-1,0,-1,2,-1,0,-1,1}, true, 2);
    check("incompatible_laplacian", 3, {1,-1,0,-1,2,-1,0,-1,1}, true, 2, true);
    check("nearly_dependent", 2, {1,1,1,1+1e-14}, true, 1);
    check("unsymmetric_swaps", 3, {0,2,0,1,0,3,4,1,5}, false, 3);
    check("unsymmetric_scaled", 2, {1e-10,2e-10,-1,2}, false, 2);
    check("unsymmetric_singular", 3, {1,2,3,2,4,6,0,1,1}, false, 2);

    // Dense fronts exceed the SIMD cutoff and force an indefinite 2-by-2 block
    {
        constexpr int n = 96;
        std::vector<double> dense(n*n);
        for (int r = 0; r < n; ++r) {
            for (int c = 0; c < n; ++c) {
                dense[r*n+c] = r == c ? (r < 2 ? 0.0 : (r%2 ? 2.0 : -2.0)) : 0.001*std::cos(0.1*(r+c));
            }
        }
        dense[1] = dense[n] = 1.0;
        check("forced_2x2_dense",n,dense,true,n);

        // Dense diagonally stable signed block guarantees at least one
        // substantial batch. Both positive and negative 1x1 D entries
        // are essential: this is a true LDLT path, never a hidden LLT.
        for (int r=0;r<n;++r) {
            for (int c=0;c<n;++c) {
                dense[r*n+c]= r == c ? (r%3==0 ? -4.0 : 4.0) :
                    0.001*std::cos(0.1*(r+c));
            }
        }
        check("signed_batch_dense",n,dense,true,n,false,true);


        // A strong future coupling postpones variable zero while several
        // intervening scalar pivots create holes in a still-large active front.
        for (int r = 0; r < n; ++r) {
            for (int c = 0; c < n; ++c) {
                dense[r*n+c] = r == c ? ((r == 0 || r == 10) ? 0.0 : (r%2 ? 2.0 : -2.0)) : 0.001*std::cos(0.1*(r+c));
            }
        }
        dense[10] = dense[10*n] = 1.0;
        check("delayed_2x2_dense",n,dense,true,n);

        // Natural ordering accepts five dense scalar pivots, then encounters
        // the strong coupling. Delaying pivot five must flush the pending
        // corrections before its front is assembled into a different index set.
        for (int r = 0; r < n; ++r) {
            for (int c = 0; c < n; ++c) {
                dense[r*n+c] = r == c ? ((r == 5 || r == 10) ? 0.0 : (r%2 ? 2.0 : -2.0))
                                      : 0.001*std::cos(0.1*(r+c));
            }
        }
        dense[5*n+10] = dense[10*n+5] = 1.0;
        check("delayed_2x2_after_scalar_panel", n, dense, true, n, false, true);

        // The two singular-diagonal partners are on opposite sides of an
        // amalgamated 32-pivot supernode boundary. This one must genuinely
        // delay a candidate into the next frontal assembly, even when blocked.
        for (int r = 0; r < n; ++r) {
            for (int c = 0; c < n; ++c) {
                dense[r*n+c] = r == c ? ((r == 31 || r == 32) ? 0.0 : 2.0) :
                    0.0001*std::cos(0.1*(r+c));
            }
        }
        dense[31*n+32] = dense[32*n+31] = 1.0;
        check("delayed_across_supernode", n, dense, true, n, false, true);

        // A full-column-rank dyadic B gives A=B*B^T exactly rank n-6.
        // Its leading triangular block stays well conditioned during elimination.
        constexpr int rank = n-6;
        std::vector<double> basis(n*rank,0.0);
        for (int r = 0; r < n; ++r) {
            for (int k = 0; k < rank; ++k) {
                if (r < rank) { basis[r*rank+k] = r == k ? 1.0 : r > k ? 1.0/64 : 0.0; }
                else { basis[r*rank+k] = (1+(r+k)%3)/32.0; }
            }
        }
        for (int r = 0; r < n; ++r) {
            for (int c = 0; c < n; ++c) {
                double value = 0.0;
                for (int k = 0; k < rank; ++k) { value += basis[r*rank+k]*basis[c*rank+k]; }
                dense[r*n+c] = value;
            }
        }
        check("dense_null6",n,dense,true,n-6);
        check("incompatible_dense_null6",n,dense,true,n-6,true);

        // Ill-conditioned full-rank SPD data must retain small finite pivots
        for (int r = 0; r < n; ++r) {
            for (int c = 0; c < n; ++c) {
                double value = r == c ? 1e-8 : 0.0;
                for (int k = 0; k < 4; ++k) {
                    value += std::sin(0.13*r+0.7*k)*std::sin(0.13*c+0.7*k);
                }
                dense[r*n+c] = value;
            }
        }
        check("ill_conditioned96_spd",n,dense,true,n);
    }

    // Large enough to exceed the arena threshold in front and factor storage.
    {
        constexpr int n=192;
        std::vector<double> dense(n*n);
        for (int r=0;r<n;++r) {
            for (int c=0;c<n;++c) {
                dense[r*n+c]=r==c ? (r%3==0 ? -4.0 : 4.0) :
                    0.0001*std::cos(0.1*(r+c));
            }
        }
        check("arena_dense",n,dense,true,n,false,true);
    }

    // Six axial bars of a free tetrahedron have six rigid-body null directions
    std::vector<double> tetra(144, 0.0);
    const double coordinates[4][3] = {{0,0,0},{1,0,0},{0,1,0},{0,0,1}};
    for (int a = 0; a < 4; ++a) {
        for (int b = a + 1; b < 4; ++b) {
            double d[3];
            double norm = 0.0;
            for (int i = 0; i < 3; ++i) { d[i] = coordinates[b][i] - coordinates[a][i]; norm += d[i] * d[i]; }
            for (int i = 0; i < 3; ++i) {
                for (int j = 0; j < 3; ++j) {
                    const double value = d[i] * d[j] / norm;
                    tetra[(3*a+i)*12+3*a+j] += value;
                    tetra[(3*b+i)*12+3*b+j] += value;
                    tetra[(3*a+i)*12+3*b+j] -= value;
                    tetra[(3*b+i)*12+3*a+j] -= value;
                }
            }
        }
    }
    check("free_tetrahedron", 12, tetra, true, 6);

    // Moderate sparse grids expose the separate pivoted-path performance cost
    for (int width : {20, 40}) {
        const int n = width * width;
        for (bool symmetric : {true, false}) {
            std::vector<double> grid(static_cast<std::size_t>(n) * n, 0.0);
            for (int i = 0; i < n; ++i) {
                grid[i*n+i] = 5.0;
                for (int j : {i + 1, i + width}) {
                    if (j >= n || (j == i + 1 && j / width != i / width)) { continue; }
                    grid[i*n+j] = symmetric ? -1.0 : -0.8;
                    grid[j*n+i] = -1.0;
                }
            }
            check("grid" + std::to_string(width), n, grid, symmetric, n);
        }
    }
    std::cout << "failures=" << failures << '\n';
    return failures == 0 ? 0 : 1;
}
