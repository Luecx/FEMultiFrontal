/**
 * @file blocked_ldlt.cpp
 * @brief True multifrontal, supernode-amalgamated symmetric indefinite LDLT.
 *
 * Threshold-selected 1x1/2x2 pivots remain exact front-local operations.
 * Only columns needed by the next pivot are updated eagerly; the full trailing
 * Schur complement is updated by a cache-blocked rank-k operation at panel
 * boundaries. Unstable fully-summed candidates are passed to parent fronts.
 * There is no Cholesky, diagonal shift, or positive-definiteness shortcut.
 */
#include "blocked_ldlt.h"
#include "pivot_factor.h"
#include "memory.h"
#include "dense.h"
#include "normalized_diagonal.h"
#include "multifrontal_engine.h"
#include "dense_panel.h"
#include "ldlt_indexed_schur.h"
#include "ldlt_extend_add.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstddef>
#include <exception>
#include <functional>
#include <iterator>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <utility>
#include <vector>

#if defined(__AVX2__) && defined(__FMA__)
#include <immintrin.h>
#endif
#ifdef _OPENMP
#include <omp.h>
#endif

namespace mf {
namespace {

// A transient Schur contribution with one consuming parent. The origin
// identifies the live tail for either direct inheritance or extend-add.
struct BlockFront : engine::PackedContribution {
    std::vector<int> rows;
};

// One writer per front: scalar pivot headers and all multiplier entries are
// appended into shared front-local arrays, with no allocations per pivot.
struct FrontPivotRecords {
    std::vector<PackedSymmetricPivot> blocks;
    memory::UninitializedIndices lower_rows;
    memory::UninitializedValues lower_values;
};

// Each accepted scalar column of a 1x1/2x2 pivot is stored independently.
// left and right are rank-major arrays with physical stride dim. Their product
// reconstructs the Schur correction in the accepted pivot order.
struct PivotPanel {
    int dim = 0;
    int rank = 0;
    std::vector<double> left;
    std::vector<double> right;

    explicit PivotPanel(int width, int capacity) : dim(width) {
        left.reserve(static_cast<std::size_t>(width) * capacity);
        right.reserve(static_cast<std::size_t>(width) * capacity);
    }
    void append(int count) {
        const std::size_t size = static_cast<std::size_t>(rank + count) * dim;
        left.resize(size, 0.0);
        right.resize(size, 0.0);
    }
    void clear() {
        rank = 0;
        left.clear();
        right.clear();
    }
};

// Consume an entire accepted pivot panel while streaming each lower-triangle
// output tile only once. Holes from noncontiguous pivoting remain supported.
// The scalar path preserves the pivot acceptance order for all corrections.
void rank_k_update(int origin, int dim, const std::vector<int>& active,
                   const PivotPanel& panel, double* values) {
    if (panel.rank == 0) { return; }
    for (std::size_t i = 0; i < active.size(); ++i) {
        const int r = active[i];
        const std::size_t physical = static_cast<std::size_t>(origin + r);
        double* const target = values + physical * (physical + 1) / 2 + origin;
        auto update_scalar = [&](std::size_t index) {
            const int c = active[index];
            double v = target[c];
            for (int p = 0; p < panel.rank; ++p) {
                const std::size_t base = static_cast<std::size_t>(p) * dim;
                v -= panel.left[base + r] * panel.right[base + c];
            }
            if (!std::isfinite(v)) {
                throw std::runtime_error("Nonfinite blocked LDLT Schur update");
            }
            target[c] = v;
        };
        std::size_t j = 0;
#if defined(__AVX2__) && defined(__FMA__)
        const __m256d sign = _mm256_set1_pd(-0.0);
        const __m256d limit = _mm256_set1_pd(std::numeric_limits<double>::max());
        for (; j + 4 <= i + 1; ) {
            const int c = active[j];
            // Use eight AVX2 accumulators for a contiguous 32-column run.
            // The sixteen/eight/four-wide and scalar paths remain unchanged.
            if (j + 32 <= i + 1 && active[j + 31] == c + 31) {
                __m256d result0 = _mm256_loadu_pd(target + c);
                __m256d result1 = _mm256_loadu_pd(target + c + 4);
                __m256d result2 = _mm256_loadu_pd(target + c + 8);
                __m256d result3 = _mm256_loadu_pd(target + c + 12);
                __m256d result4 = _mm256_loadu_pd(target + c + 16);
                __m256d result5 = _mm256_loadu_pd(target + c + 20);
                __m256d result6 = _mm256_loadu_pd(target + c + 24);
                __m256d result7 = _mm256_loadu_pd(target + c + 28);
                for (int p = 0; p < panel.rank; ++p) {
                    const std::size_t base = static_cast<std::size_t>(p) * dim;
                    const __m256d l = _mm256_set1_pd(panel.left[base + r]);
                    const double* const u = panel.right.data() + base + c;
                    result0 = _mm256_sub_pd(result0, _mm256_mul_pd(l, _mm256_loadu_pd(u)));
                    result1 = _mm256_sub_pd(result1, _mm256_mul_pd(l, _mm256_loadu_pd(u + 4)));
                    result2 = _mm256_sub_pd(result2, _mm256_mul_pd(l, _mm256_loadu_pd(u + 8)));
                    result3 = _mm256_sub_pd(result3, _mm256_mul_pd(l, _mm256_loadu_pd(u + 12)));
                    result4 = _mm256_sub_pd(result4, _mm256_mul_pd(l, _mm256_loadu_pd(u + 16)));
                    result5 = _mm256_sub_pd(result5, _mm256_mul_pd(l, _mm256_loadu_pd(u + 20)));
                    result6 = _mm256_sub_pd(result6, _mm256_mul_pd(l, _mm256_loadu_pd(u + 24)));
                    result7 = _mm256_sub_pd(result7, _mm256_mul_pd(l, _mm256_loadu_pd(u + 28)));
                }
                const __m256d finite0 = _mm256_cmp_pd(_mm256_andnot_pd(sign, result0), limit, _CMP_LE_OQ);
                const __m256d finite1 = _mm256_cmp_pd(_mm256_andnot_pd(sign, result1), limit, _CMP_LE_OQ);
                const __m256d finite2 = _mm256_cmp_pd(_mm256_andnot_pd(sign, result2), limit, _CMP_LE_OQ);
                const __m256d finite3 = _mm256_cmp_pd(_mm256_andnot_pd(sign, result3), limit, _CMP_LE_OQ);
                const __m256d finite4 = _mm256_cmp_pd(_mm256_andnot_pd(sign, result4), limit, _CMP_LE_OQ);
                const __m256d finite5 = _mm256_cmp_pd(_mm256_andnot_pd(sign, result5), limit, _CMP_LE_OQ);
                const __m256d finite6 = _mm256_cmp_pd(_mm256_andnot_pd(sign, result6), limit, _CMP_LE_OQ);
                const __m256d finite7 = _mm256_cmp_pd(_mm256_andnot_pd(sign, result7), limit, _CMP_LE_OQ);
                if (_mm256_movemask_pd(finite0) != 15 ||
                    _mm256_movemask_pd(finite1) != 15 ||
                    _mm256_movemask_pd(finite2) != 15 ||
                    _mm256_movemask_pd(finite3) != 15 ||
                    _mm256_movemask_pd(finite4) != 15 ||
                    _mm256_movemask_pd(finite5) != 15 ||
                    _mm256_movemask_pd(finite6) != 15 ||
                    _mm256_movemask_pd(finite7) != 15) {
                    throw std::runtime_error("Nonfinite blocked LDLT Schur update");
                }
                _mm256_storeu_pd(target + c, result0);
                _mm256_storeu_pd(target + c + 4, result1);
                _mm256_storeu_pd(target + c + 8, result2);
                _mm256_storeu_pd(target + c + 12, result3);
                _mm256_storeu_pd(target + c + 16, result4);
                _mm256_storeu_pd(target + c + 20, result5);
                _mm256_storeu_pd(target + c + 24, result6);
                _mm256_storeu_pd(target + c + 28, result7);
                j += 32;
                continue;
            }
            // Consume sixteen contiguous columns with four independent AVX2
            // accumulators. This amortizes the pivot broadcast and rank-loop
            // overhead on large fronts, retaining exact per-entry pivot order.
            if (j + 16 <= i + 1 && active[j + 15] == c + 15) {
                __m256d result0 = _mm256_loadu_pd(target + c);
                __m256d result1 = _mm256_loadu_pd(target + c + 4);
                __m256d result2 = _mm256_loadu_pd(target + c + 8);
                __m256d result3 = _mm256_loadu_pd(target + c + 12);
                for (int p = 0; p < panel.rank; ++p) {
                    const std::size_t base = static_cast<std::size_t>(p) * dim;
                    const __m256d l = _mm256_set1_pd(panel.left[base + r]);
                    const double* const u = panel.right.data() + base + c;
                    result0 = _mm256_sub_pd(result0, _mm256_mul_pd(l, _mm256_loadu_pd(u)));
                    result1 = _mm256_sub_pd(result1, _mm256_mul_pd(l, _mm256_loadu_pd(u + 4)));
                    result2 = _mm256_sub_pd(result2, _mm256_mul_pd(l, _mm256_loadu_pd(u + 8)));
                    result3 = _mm256_sub_pd(result3, _mm256_mul_pd(l, _mm256_loadu_pd(u + 12)));
                }
                const __m256d finite0 = _mm256_cmp_pd(_mm256_andnot_pd(sign, result0), limit, _CMP_LE_OQ);
                const __m256d finite1 = _mm256_cmp_pd(_mm256_andnot_pd(sign, result1), limit, _CMP_LE_OQ);
                const __m256d finite2 = _mm256_cmp_pd(_mm256_andnot_pd(sign, result2), limit, _CMP_LE_OQ);
                const __m256d finite3 = _mm256_cmp_pd(_mm256_andnot_pd(sign, result3), limit, _CMP_LE_OQ);
                if (_mm256_movemask_pd(finite0) != 15 || _mm256_movemask_pd(finite1) != 15 ||
                    _mm256_movemask_pd(finite2) != 15 || _mm256_movemask_pd(finite3) != 15) {
                    throw std::runtime_error("Nonfinite blocked LDLT Schur update");
                }
                _mm256_storeu_pd(target + c, result0);
                _mm256_storeu_pd(target + c + 4, result1);
                _mm256_storeu_pd(target + c + 8, result2);
                _mm256_storeu_pd(target + c + 12, result3);
                j += 16;
                continue;
            }
            // Eight/four-wide fallback preserves the previous kernel for
            // shorter consecutive runs; holes retain scalar handling.
            if (j + 8 <= i + 1 && active[j + 7] == c + 7) {
                __m256d result0 = _mm256_loadu_pd(target + c);
                __m256d result1 = _mm256_loadu_pd(target + c + 4);
                for (int p = 0; p < panel.rank; ++p) {
                    const std::size_t base = static_cast<std::size_t>(p) * dim;
                    const __m256d l = _mm256_set1_pd(panel.left[base + r]);
                    const double* const u = panel.right.data() + base + c;
                    result0 = _mm256_sub_pd(result0, _mm256_mul_pd(l, _mm256_loadu_pd(u)));
                    result1 = _mm256_sub_pd(result1, _mm256_mul_pd(l, _mm256_loadu_pd(u + 4)));
                }
                const __m256d finite0 = _mm256_cmp_pd(_mm256_andnot_pd(sign, result0), limit, _CMP_LE_OQ);
                const __m256d finite1 = _mm256_cmp_pd(_mm256_andnot_pd(sign, result1), limit, _CMP_LE_OQ);
                if (_mm256_movemask_pd(finite0) != 15 || _mm256_movemask_pd(finite1) != 15) {
                    throw std::runtime_error("Nonfinite blocked LDLT Schur update");
                }
                _mm256_storeu_pd(target + c, result0);
                _mm256_storeu_pd(target + c + 4, result1);
                j += 8;
                continue;
            }
            if (active[j + 3] != c + 3) {
                update_scalar(j++);
                continue;
            }
            __m256d result = _mm256_loadu_pd(target + c);
            for (int p = 0; p < panel.rank; ++p) {
                const std::size_t base = static_cast<std::size_t>(p) * dim;
                const __m256d l = _mm256_set1_pd(panel.left[base + r]);
                const __m256d u = _mm256_loadu_pd(panel.right.data() + base + c);
                result = _mm256_sub_pd(result, _mm256_mul_pd(l, u));
            }
            const __m256d finite = _mm256_cmp_pd(_mm256_andnot_pd(sign, result), limit, _CMP_LE_OQ);
            if (_mm256_movemask_pd(finite) != 15) {
                throw std::runtime_error("Nonfinite blocked LDLT Schur update");
            }
            _mm256_storeu_pd(target + c, result);
            j += 4;
        }
#endif
        for (; j <= i; ++j) { update_scalar(j); }
    }
}

} // anonymous namespace

void factorize_blocked_ldlt(PivotFactor& factor, const GeneralMatrix& input,
                            const Symbolic& symbolic) {
    factor.ready = false;
    if (factor.rank_tolerance <= 0.0 || !std::isfinite(factor.rank_tolerance) ||
        factor.pivot_tolerance <= 0.0 || factor.pivot_tolerance > 0.5 ||
        !std::isfinite(factor.pivot_tolerance) || factor.threads < 1 ||
        factor.block_size < 2 || factor.block_size > 256 ||
        symbolic.parent.size() != static_cast<std::size_t>(input.n)) {
        throw std::runtime_error("Invalid blocked LDLT settings");
    }
#ifndef _OPENMP
    if (factor.threads > 1) {
        throw std::runtime_error("Parallel blocked LDLT requires WITH_OPENMP=1");
    }
#endif
    const int n = input.n;
    const int max_supernode_size = factor.supernode_size == 0
        ? factor.block_size : factor.supernode_size;
    if (max_supernode_size < 1 || max_supernode_size > 256) {
        throw std::runtime_error("Invalid blocked LDLT supernode size");
    }
    factor.matrix = &input;
    factor.blocks.clear();
    factor.solve_plan={};
    factor.packed_blocks.clear();
    factor.packed_lower_rows.clear();
    factor.packed_lower_values.clear();
    factor.rank = factor.positive_directions = factor.negative_directions =
        factor.two_by_two_pivots = 0;
    factor.delayed_candidates = factor.maximum_front = 0;
    factor.blocked_panels = factor.grouped_fronts = 0;
    factor.fast_path_pivots = factor.fallback_searches = factor.relaxed_groups = 0;
    factor.minimum_pivot = std::numeric_limits<double>::infinity();

    // Validate exactly mirrored symmetric entries and derive lower CSC starts.
    // The same congruent equilibration as the original LDLT path is retained.
    std::vector<std::size_t> lower_start = input.ptr;
    factor.row_scale.assign(n, 0.0);
    for (int c = 0; c < n; ++c) {
        for (auto p = lower_start[c]; p < input.ptr[c + 1]; ++p) {
            const int r = input.row[p];
            const double value = input.value[p];
            if (r < c || !std::isfinite(value)) {
                throw std::runtime_error("LDLT requires canonical symmetric values; use from_symmetric");
            }
            if (r > c) {
                auto& mirror = lower_start[r];
                if (mirror >= input.ptr[r+1] || input.row[mirror] != c ||
                    input.value[mirror] != value) {
                    throw std::runtime_error("LDLT requires canonical symmetric values; use from_symmetric");
                }
                ++mirror;
            }
            const double magnitude = std::abs(value);
            factor.row_scale[r] = std::max(factor.row_scale[r], magnitude);
            factor.row_scale[c] = std::max(factor.row_scale[c], magnitude);
        }
    }
    for (double& s : factor.row_scale) {
        s = s > 0.0 ? 1.0 / std::sqrt(s) : 1.0;
    }
    factor.column_scale = factor.row_scale;

    // Group exact links and cheaply amalgamate nearly identical unary fronts.
    // Relaxed merges admit only a few additional structural rows; branching
    // nodes are kept separate so all children are fully assembled first.
    // The dense front below always unions the patterns of every member.
    // Limit narrow fronts to 32 pivots, retaining the requested maximum
    // for wider fronts. Zero explicitly restores fixed-width grouping
    // for comparisons. The requested supernode size remains a hard cap.
    int small_front_cutoff=768;
    if (const char* setting=std::getenv("FEMF_LDLT_ADAPTIVE_FRONT")) {
        char* end=nullptr;
        const long value=std::strtol(setting,&end,10);
        if (end==setting || *end!='\0' || value<0 ||
            value>std::numeric_limits<int>::max()) {
            throw std::runtime_error("Invalid FEMF_LDLT_ADAPTIVE_FRONT");
        }
        small_front_cutoff=static_cast<int>(value);
    }
    engine::MultifrontalEngine<BlockFront> driver(symbolic,max_supernode_size,true,
                                                   small_front_cutoff);
    const auto& front_groups=driver.groups;
    const auto& group_first=front_groups.first;
    const auto& group_width=front_groups.width;

    driver.prepare_contributions();
    auto& contributions=driver.contributions;
    std::vector<FrontPivotRecords> records(n);
    const bool serial = factor.threads == 1;
    if (serial) {
        // Serial fronts emit multipliers in symbolic postorder. Reserve from
        // the structural pattern, with room for modest fill from delayed pivots.
        const auto capacity = symbolic.row.size() + static_cast<std::size_t>(n);
        factor.packed_lower_rows.reserve(capacity);
        factor.packed_lower_values.reserve(capacity);
    }
    std::vector<std::size_t> delays(n, 0), widths(n, 0), panels(n, 0), groups(n, 0);
    std::vector<std::size_t> fast_pivots(n, 0), fallback_searches(n, 0), relaxed_groups(n, 0);
    std::vector<std::size_t> normalized_attempts(n,0), normalized_accepted(n,0), normalized_pivots(n,0);
    std::vector<double> normalized_schur_flops(n,0.0);
    factor.normalized_panel_pivots = 0;
    using Clock = std::chrono::steady_clock;
    const bool profile = std::getenv("FEMF_LDLT_PROFILE") != nullptr;
    std::vector<double> assembly_s(n,0.0), search_s(n,0.0), schur_s(n,0.0), front_s(n,0.0);
    // Fine-grained bins are disjoint from each other and from the coarse
    // assembly/search/Schur bins. One writer per front avoids atomics.
    // Keep the fine-grained arrays empty unless profiling is requested.
    std::vector<double> setup_s(profile ? n : 0,0.0);
    std::vector<double> cache_refresh_s(profile ? n : 0,0.0);
    std::vector<std::size_t> pivot_major_cache_rows(profile ? n : 0,0);
    std::vector<std::size_t> simd_cache_apply_quads(profile ? n : 0,0);
    std::vector<std::size_t> segmented_extend_add_rows(profile ? n : 0,0);
    std::vector<std::size_t> segmented_extend_add_sources(profile ? n : 0,0);
    std::vector<double> cache_apply_s(profile ? n : 0,0.0);
    std::vector<double> panel_build_s(profile ? n : 0,0.0);
    std::vector<double> pivot_bookkeeping_s(profile ? n : 0,0.0);
    std::vector<double> contribution_s(profile ? n : 0,0.0);
    // Subphases of assembly and contribution; included in the parent bins,
    // not additional elapsed time.
    std::vector<double> front_prepare_s(profile ? n : 0,0.0);
    std::vector<double> original_assemble_s(profile ? n : 0,0.0);
    std::vector<double> extend_add_s(profile ? n : 0,0.0);
    std::vector<double> contribution_copy_s(profile ? n : 0,0.0);
    std::vector<double> contribution_move_s(profile ? n : 0,0.0);
    std::vector<std::size_t> contribution_copy_entries(profile ? n : 0,0);
    std::vector<std::size_t> contribution_moved_fronts(profile ? n : 0,0);
    // Subphases of front_prepare_s, not additional time.
    std::vector<double> front_row_union_s(profile ? n : 0,0.0);
    std::vector<double> front_zero_s(profile ? n : 0,0.0);
    std::vector<double> front_position_map_s(profile ? n : 0,0.0);
    std::vector<std::size_t> front_contained_sources(profile ? n : 0,0);
    std::vector<std::size_t> front_merged_sources(profile ? n : 0,0);
    std::vector<std::vector<int>> worker_positions(factor.threads);
    // Serial traversal cannot suspend for another front; parallel tasks retain private scratch.
    std::vector<double> serial_scaled_panel,serial_signed_panel,serial_shared_signs,serial_schur_scratch;
    std::vector<double> serial_trial_csc,serial_trial_inverse,serial_trial_d,serial_trial_signs;
    std::vector<const double*> serial_shared_columns;
    std::vector<double*> serial_trial_columns;
    auto& failed=driver.failed;

    auto process = [&](int owner) {
        if (group_width[owner] == 0) { return; }
        const int bottom = group_first[owner];
        std::vector<int> members;
        members.reserve(group_width[owner]);
        for (int node = bottom;; node = symbolic.parent[node]) {
            members.push_back(node);
            if (node == owner) { break; }
        }
        groups[owner] = 1;
        const auto started = profile ? Clock::now() : Clock::time_point{};
        bool exact_group = true;
        for (std::size_t k = 1; k < members.size(); ++k) {
            if (symbolic.reuse_child[members[k]] != members[k-1]) {
                exact_group = false;
            }
        }
        relaxed_groups[owner] = !exact_group;
        auto& owner_records   = records[owner];
        auto& recorded_rows   = serial ? factor.packed_lower_rows   : owner_records.lower_rows;
        auto& recorded_values = serial ? factor.packed_lower_values : owner_records.lower_values;
        owner_records.blocks.reserve(members.size());

        BlockFront front;
        const auto first = symbolic.row.begin() + symbolic.ptr[bottom];
        const auto last = symbolic.row.begin() + symbolic.ptr[bottom + 1];
        int reusable = symbolic.reuse_child[bottom];
        bool inherited = exact_group && reusable != -1 &&
            contributions[reusable].rows.size() == static_cast<std::size_t>(last - first) &&
            std::equal(first, last, contributions[reusable].rows.begin());
        const auto row_union_started = profile ? Clock::now() : Clock::time_point{};
        if (inherited) {
            front = std::move(contributions[reusable]);
            contributions[reusable] = BlockFront{};
        } else {
            // Symbolic column rows and completed child contribution rows are
            // sorted. Build their union incrementally in linear time per input
            // list rather than concatenate duplicates and re-sort the entire
            // potentially large frontal row pattern.
            front.rows.assign(first, last);
            std::vector<int> merged;
            auto add_sorted = [&](auto begin, auto end) {
                if (begin==end) { return; }
                if (std::includes(front.rows.begin(),front.rows.end(),begin,end)) {
                    if (profile) { ++front_contained_sources[owner]; }
                    return;
                }
                merged.clear();
                merged.reserve(front.rows.size()+static_cast<std::size_t>(end-begin));
                std::set_union(front.rows.begin(),front.rows.end(),begin,end,
                               std::back_inserter(merged));
                front.rows.swap(merged);
                if (profile) { ++front_merged_sources[owner]; }
            };
            // An exact group follows reuse_child at every link. Symbolic
            // analysis proves that each parent pattern equals its child's
            // trailing suffix, so all higher members are already contained
            // in the bottom column. Only relaxed groups need these unions.
            // Still merge all numeric child rows, including delayed pivots.
            if (!exact_group) {
                for (std::size_t k=1;k<members.size();++k) {
                    const int member=members[k];
                    add_sorted(symbolic.row.begin()+symbolic.ptr[member],
                               symbolic.row.begin()+symbolic.ptr[member+1]);
                }
            }
            for (int child=symbolic.first_child[bottom]; child!=-1;
                 child=symbolic.next_child[child]) {
                const auto& rows=contributions[child].rows;
                add_sorted(rows.begin(),rows.end());
            }
            // Preserve the original strict-unique row invariant even if an
            // input range contains repeated indices.
            front.rows.erase(std::unique(front.rows.begin(),front.rows.end()),front.rows.end());
        }
        if (profile) {
            front_row_union_s[owner] += std::chrono::duration<double>(
                Clock::now()-row_union_started).count();
        }
        // Check the assembled row union, which includes delays from every
        // child, before using the first child's contribution as the buffer.
        const int first_child = symbolic.first_child[bottom];
        if (!inherited && first_child != -1 &&
            front.rows == contributions[first_child].rows) {
            front = std::move(contributions[first_child]);
            contributions[first_child] = BlockFront{};
            reusable = first_child;
            inherited = true;
        }
        if (!inherited) {
            // The frontal matrix must remain fully zero-initialized: original
            // columns and child contributions are subsequently added into it.
            const auto zero_started = profile ? Clock::now() : Clock::time_point{};
            const auto width = static_cast<std::size_t>(front.rows.size());
            front.reset(static_cast<int>(width));
            if (profile) {
                front_zero_s[owner] += std::chrono::duration<double>(
                    Clock::now()-zero_started).count();
            }
        }
        const int width = static_cast<int>(front.rows.size());
        widths[owner] = width;
        double* const values = front.values.data();
        auto at = [&](int r, int c) -> double& {
            return values[engine::PackedContribution::offset(front.origin,std::max(r,c),std::min(r,c))];
        };

        // A worker's map is live only while assembling its current front;
        // there is no internal task scheduling in this process.
        int worker = 0;
#ifdef _OPENMP
        worker = omp_get_thread_num();
#endif
        const auto position_map_started = profile ? Clock::now() : Clock::time_point{};
        auto& positions = worker_positions[worker];
        if (width >= 16 && positions.empty()) { positions.resize(n); }
        if (width >= 16) {
            for (int i = 0; i < width; ++i) { positions[front.rows[i]] = i; }
        }
        if (profile) {
            front_position_map_s[owner] += std::chrono::duration<double>(
                Clock::now()-position_map_started).count();
        }
        auto locate = [&](int id) {
            return width >= 16 ? positions[id] :
                static_cast<int>(std::lower_bound(front.rows.begin(), front.rows.end(), id) -
                                 front.rows.begin());
        };

        if (profile) {
            front_prepare_s[owner] += std::chrono::duration<double>(
                Clock::now()-started).count();
        }
        const auto original_started = profile ? Clock::now() : Clock::time_point{};
        // Assemble every original lower column of the supernode exactly once.
        // Each higher member's column is already in the bottom member's pattern.
        for (int member : members) {
            const int pivot = locate(member);
            for (auto p = lower_start[member]; p < input.ptr[member + 1]; ++p) {
                const int r = input.row[p];
                at(locate(r), pivot) += (input.value[p] * factor.row_scale[r]) *
                                       factor.row_scale[member];
            }
        }

        if (profile) {
            original_assemble_s[owner] += std::chrono::duration<double>(
                Clock::now()-original_started).count();
        }
        const auto extend_started = profile ? Clock::now() : Clock::time_point{};
        // Extend-add completed child Schur blocks. A child's delayed variables
        // travel with its rows and can enlarge this symbolic supernode.
        for (int child = symbolic.first_child[bottom]; child != -1;
             child = symbolic.next_child[child]) {
            if (inherited && child == reusable) { continue; }
            auto& source = contributions[child];
            std::vector<int> child_map;
            child_map.reserve(source.rows.size());
            for (int id : source.rows) { child_map.push_back(locate(id)); }
            const dense::ExtendAddPlan segments =
                dense::plan_segmented_extend_add(child_map);
            if (profile && segments.enabled) {
                ++segmented_extend_add_sources[owner];
                segmented_extend_add_rows[owner] += child_map.size();
            }
            for (std::size_t r = 0; r < child_map.size(); ++r) {
                const std::size_t sr = static_cast<std::size_t>(source.origin) + r;
                const double* const from = source.values.data() +
                    sr * (sr + 1) / 2 + source.origin;
                const std::size_t tr = static_cast<std::size_t>(front.origin + child_map[r]);
                double* const to = values + tr * (tr + 1) / 2 + front.origin;
                dense::extend_add_row(to,from,static_cast<int>(r),child_map.data(),segments);
            }
            source = BlockFront{};
        }

        if (profile) {
            extend_add_s[owner] += std::chrono::duration<double>(
                Clock::now()-extend_started).count();
            assembly_s[owner] += std::chrono::duration<double>(Clock::now()-started).count();
        }
        const auto setup_started = profile ? Clock::now() : Clock::time_point{};
        std::vector<int> active(width);
        std::iota(active.begin(), active.end(), 0);
        PivotPanel panel(width, factor.block_size);

        // Incrementally maintain fully summed candidate diagonals. Keep up
        // to eight complete candidate rows as a tiny pivot workspace so the
        // threshold test does not re-evaluate rank-length dot products for
        // the same row on every accepted pivot.
        constexpr int cache_capacity = 8;
        std::vector<double> diagonal;
        std::vector<double> cached_values;
        std::vector<int> cache_slot;
        std::array<int,cache_capacity> cached_ids{};
        cached_ids.fill(-1);
        {
            diagonal.resize(width);
            cached_values.resize(static_cast<std::size_t>(cache_capacity)*width);
            cache_slot.assign(width,-1);
            for (int r=0;r<width;++r) { diagonal[r]=at(r,r); }
        }
        if (profile) {
            setup_s[owner] += std::chrono::duration<double>(Clock::now()-setup_started).count();
        }
        auto raw_current = [&](int r,int c) {
            double result=at(r,c);
            for (int p=0;p<panel.rank;++p) {
                const auto base=static_cast<std::size_t>(p)*width;
                result-=panel.left[base+r]*panel.right[base+c];
            }
            if (!std::isfinite(result)) {
                throw std::runtime_error("Nonfinite blocked LDLT candidate");
            }
            return result;
        };
        auto current = [&](int r,int c) {
            {
                if (r==c) { return diagonal[r]; }
                if (cache_slot[r]>=0) {
                    return cached_values[static_cast<std::size_t>(cache_slot[r])*width+c];
                }
                if (cache_slot[c]>=0) {
                    return cached_values[static_cast<std::size_t>(cache_slot[c])*width+r];
                }
            }
            return raw_current(r,c);
        };
        auto refresh_candidates = [&](std::size_t count) {
                        const int keep=static_cast<int>(std::min<std::size_t>(cache_capacity,count));
            // Only cache rows in the current lookahead. Delayed rows can
            // remain unchanged for many iterations, retaining their slots.
            for (int slot=0;slot<cache_capacity;++slot) {
                const int r=cached_ids[slot];
                if (r<0) { continue; }
                bool needed=false;
                for (int j=0;j<keep;++j) {
                    if (active[j]==r) { needed=true; break; }
                }
                if (!needed) {
                    cache_slot[r]=-1;
                    cached_ids[slot]=-1;
                }
            }
            for (int j=0;j<keep;++j) {
                const int r=active[j];
                if (cache_slot[r]>=0) { continue; }
                int slot=0;
                while (slot<cache_capacity && cached_ids[slot]>=0) { ++slot; }
                if (slot==cache_capacity) {
                    throw std::runtime_error("LDLT candidate cache exhausted");
                }
                // This is done exactly once when a candidate enters the
                // lookahead, not once per failed threshold check.
                double* row=cached_values.data()+static_cast<std::size_t>(slot)*width;
                if (panel.rank >= 4) {
                    if (profile) { ++pivot_major_cache_rows[owner]; }
                    // Before: for each active c, recompute a pivot-major dot
                    // product with strided reads through left/right.
                    // Now: copy the physical front row once, then stream
                    // each pivot panel's contiguous R[p,:] into the cache
                    // row. Every individual c still accumulates pivots in
                    // the original accepted order, including signed 2x2 D.
                    for (int c:active) { row[c]=at(r,c); }
#if defined(__AVX2__) && defined(__FMA__)
                    // Keep the candidate tile in registers across the entire
                    // accepted rank. Every entry receives the same ordered
                    // FMA sequence as in the pivot-major streaming path.
                    auto update_tile = [&]<int V>(int c) {
                        __m256d acc[V];
                        for (int v=0;v<V;++v) {
                            acc[v]=_mm256_loadu_pd(row+c+4*v);
                        }
                        for (int p=0;p<panel.rank;++p) {
                            const auto base=static_cast<std::size_t>(p)*width;
                            const __m256d alpha=_mm256_set1_pd(panel.left[base+r]);
                            const double* right=panel.right.data()+base+c;
                            for (int v=0;v<V;++v) {
                                acc[v]=_mm256_fnmadd_pd(alpha,_mm256_loadu_pd(right+4*v),acc[v]);
                            }
                        }
                        for (int v=0;v<V;++v) {
                            _mm256_storeu_pd(row+c+4*v,acc[v]);
                        }
                    };
                    std::size_t j=0;
                    while (j<active.size()) {
                        const int c=active[j];
                        // Sorted unique active indices: equal span implies
                        // no holes. Preserve the incumbent grouping of four.
                        if (j+32<=active.size() && active[j+31]==c+31) {
                            update_tile.template operator()<8>(c);
                            j+=32;
                        } else if (j+16<=active.size() && active[j+15]==c+15) {
                            update_tile.template operator()<4>(c);
                            j+=16;
                        } else if (j+4<=active.size() && active[j+3]==c+3) {
                            update_tile.template operator()<1>(c);
                            j+=4;
                        } else {
                            double value=row[c];
                            for (int p=0;p<panel.rank;++p) {
                                const auto base=static_cast<std::size_t>(p)*width;
                                value-=panel.left[base+r]*panel.right[base+c];
                            }
                            row[c]=value;
                            ++j;
                        }
                    }
#else
                    for (int p=0;p<panel.rank;++p) {
                        const auto base=static_cast<std::size_t>(p)*width;
                        const double alpha=panel.left[base+r];
                        const double* const right=panel.right.data()+base;
                        for (int c:active) { row[c]-=alpha*right[c]; }
                    }
#endif
                    for (int c:active) {
                        if (!std::isfinite(row[c])) {
                            throw std::runtime_error("Nonfinite blocked LDLT candidate");
                        }
                    }
                } else {
                    // Exact incumbent scalar dot-product reconstruction,
                    // retained for controlled performance A/B and rollback.
                    for (int c:active) { row[c]=raw_current(r,c); }
                }
                cached_ids[slot]=r;
                cache_slot[r]=slot;
            }
        };
        auto apply_new_pivots_to_cache = [&](int base_rank,int count) {
                        for (int p=base_rank;p<base_rank+count;++p) {
                const auto base=static_cast<std::size_t>(p)*width;
                for (int r:active) {
                    diagonal[r]-=panel.left[base+r]*panel.right[base+r];
                    if (!std::isfinite(diagonal[r])) {
                        throw std::runtime_error("Nonfinite LDLT cached diagonal");
                    }
                }
                for (int slot=0;slot<cache_capacity;++slot) {
                    const int r=cached_ids[slot];
                    if (r<0) { continue; }
                    const double multiplier=panel.left[base+r];
                    double* row=cached_values.data()+static_cast<std::size_t>(slot)*width;
                    const double* const right=panel.right.data()+base;
                    std::size_t j=0;
#if defined(__AVX2__) && defined(__FMA__)
                    {
                        const __m256d alpha=_mm256_set1_pd(multiplier);
                        const __m256d sign=_mm256_set1_pd(-0.0);
                        const __m256d limit=_mm256_set1_pd(
                            std::numeric_limits<double>::max());
                        for (;j+4<=active.size();) {
                            const int c=active[j];
                            if (active[j+3]==c+3) {
                                // Process four adjacent active columns in
                                // physical row order. Each entry receives one
                                // pivot correction, preserving the incumbent
                                // accepted-pivot arithmetic sequence.
                                const __m256d prior=_mm256_loadu_pd(row+c);
                                const __m256d delta=_mm256_loadu_pd(right+c);
                                const __m256d next=_mm256_fnmadd_pd(alpha,delta,prior);
                                const __m256d finite=_mm256_cmp_pd(
                                    _mm256_andnot_pd(sign,next),limit,_CMP_LE_OQ);
                                if (_mm256_movemask_pd(finite)!=15) {
                                    throw std::runtime_error(
                                        "Nonfinite LDLT cached candidate row");
                                }
                                _mm256_storeu_pd(row+c,next);
                                if (profile) { ++simd_cache_apply_quads[owner]; }
                                j+=4;
                            } else {
                                row[c]-=multiplier*right[c];
                                if (!std::isfinite(row[c])) {
                                    throw std::runtime_error(
                                        "Nonfinite LDLT cached candidate row");
                                }
                                ++j;
                            }
                        }
                    }
#endif
                    for (;j<active.size();++j) {
                        const int c=active[j];
                        row[c]-=multiplier*right[c];
                        if (!std::isfinite(row[c])) {
                            throw std::runtime_error("Nonfinite LDLT cached candidate row");
                        }
                    }
                }
            }
        };
        // A batch may leave the diagonal cache stale only when no pivot
        // selection can occur before this panel is flushed.
        bool batch_diagonal_stale = false;
        std::vector<double> local_scaled_panel,local_signed_panel,local_shared_signs,local_schur_scratch;
        std::vector<double> local_trial_csc,local_trial_inverse,local_trial_d,local_trial_signs;
        std::vector<const double*> local_shared_columns;
        std::vector<double*> local_trial_columns;
        auto& scaled_panel=serial ? serial_scaled_panel : local_scaled_panel;
        auto& signed_panel=serial ? serial_signed_panel : local_signed_panel;
        auto& shared_signs=serial ? serial_shared_signs : local_shared_signs;
        auto& shared_scratch=serial ? serial_schur_scratch : local_schur_scratch;
        auto& trial_csc=serial ? serial_trial_csc : local_trial_csc;
        auto& trial_inverse=serial ? serial_trial_inverse : local_trial_inverse;
        auto& trial_d=serial ? serial_trial_d : local_trial_d;
        auto& trial_signs=serial ? serial_trial_signs : local_trial_signs;
        auto& shared_columns=serial ? serial_shared_columns : local_shared_columns;
        auto& trial_columns=serial ? serial_trial_columns : local_trial_columns;
        auto flush = [&] {
            if (panel.rank == 0) { return; }
            const auto t = profile ? Clock::now() : Clock::time_point{};
            // Normalize all accepted block sizes/signs for contiguous large
            // Schur updates. Keep the general indexed path for holes or an
            // unusable block transform. Panel.left remains unit-lower for
            // the front-local threshold search and diagonal cache.
            bool shared_schur=
                active.size()>=512 && panel.rank>=8 &&
                active.back()-active.front()+1==static_cast<int>(active.size());
            std::size_t first_block=owner_records.blocks.size();
            int block_rank=0;
            if (shared_schur) {
                while (block_rank<panel.rank && first_block>0) {
                    block_rank+=owner_records.blocks[--first_block].size;
                }
                shared_schur=block_rank==panel.rank;
            }
            if (shared_schur) {
                const int count=static_cast<int>(active.size());
                const int first=active.front();
                scaled_panel.resize(static_cast<std::size_t>(count)*panel.rank);
                shared_columns.resize(panel.rank);
                shared_signs.resize(panel.rank);
                int p=0;
                for (std::size_t i=first_block;i<owner_records.blocks.size();++i) {
                    const auto& block=owner_records.blocks[i];
                    dense::NormalizedDiagonal d;
                    if (!dense::normalized_diagonal(block.size,block.diagonal,d)) {
                        shared_schur=false;
                        break;
                    }
                    const double* l0=panel.left.data()+static_cast<std::size_t>(p)*width+first;
                    double* w0=scaled_panel.data()+static_cast<std::size_t>(p)*count;
                    shared_columns[p]=w0;
                    shared_signs[p]=d.signs[0];
                    if (block.size==1) {
                        for (int r=0;r<count;++r) { w0[r]=l0[r]*d.b[0]; }
                    } else {
                        const double* l1=l0+width;
                        double* w1=w0+count;
                        shared_columns[p+1]=w1;
                        shared_signs[p+1]=d.signs[1];
                        for (int r=0;r<count;++r) {
                            w0[r]=l0[r]*d.b[0]+l1[r]*d.b[2];
                            w1[r]=l0[r]*d.b[1]+l1[r]*d.b[3];
                        }
                    }
                    p+=block.size;
                }
            }
            if (shared_schur) {
                dense::rank_k_subtract_normalized(static_cast<int>(active.size()),panel.rank,
                    shared_columns.data(),values,front.origin+active.front(),shared_scratch,shared_signs.data());
                // Cached diagonals used the unnormalized arithmetic; refresh
                // them from the actual Schur matrix after the update.
                batch_diagonal_stale=true;
            } else if (active.size() >= 96 && panel.rank >= 8) {
                dense::rank_k_ldlt_indexed_packed(front.origin,width,active,panel.rank,
                    panel.left.data(),panel.right.data(),values,&shared_scratch);
            } else {
                rank_k_update(front.origin, width, active, panel, values);
            }
            if (profile) {
                schur_s[owner] += std::chrono::duration<double>(Clock::now()-t).count();
            }
            ++panels[owner];
            panel.clear();
            {
                for (int slot=0;slot<cache_capacity;++slot) { cached_ids[slot]=-1; }
                std::fill(cache_slot.begin(),cache_slot.end(),-1);
                if (batch_diagonal_stale) {
                    // The Schur update has materialized the current diagonal.
                    // Rebuild once instead of applying every pivot to every
                    // surviving cached diagonal. If this front is finished,
                    // there is no need to write the cache at all.
                    const bool need_cache = !active.empty() && front.rows[active.front()] <= owner;
                    for (int r : active) {
                        const double d = at(r,r);
                        if (!std::isfinite(d)) {
                            throw std::runtime_error("Nonfinite LDLT flushed batch diagonal");
                        }
                        if (need_cache) { diagonal[r] = d; }
                    }
                    batch_diagonal_stale = false;
                }
                // Otherwise cached diagonals already include every accepted
                // correction. Fresh rows are always rebuilt after a flush.
            }
        };

        while (!active.empty()) {
            // Limit a panel's rank; a 2x2 pivot must not straddle its boundary.
            if (panel.rank >= factor.block_size - 1) { flush(); }
            const auto eligible_end = std::upper_bound(
                active.begin(), active.end(), owner,
                [&](int id, int local) { return id < front.rows[local]; });
            const auto eligible_count = static_cast<std::size_t>(eligible_end - active.begin());
            if (eligible_count == 0) { break; }

            // Try a normalized signed scalar LDLT panel in private CSC
            // storage, using the same leading-block and rectangular kernels
            // as LLT. Commit only after full-column threshold validation.
            if (
                panel.rank == 0 && eligible_count >= 4 && factor.block_size >= 5) {
                const auto started_trial = profile ? Clock::now() : Clock::time_point{};
                const int m = static_cast<int>(active.size());
                int k = std::min({static_cast<int>(eligible_count),
                    factor.block_size-1});
                if (k >= 4) {
                    ++normalized_attempts[owner];
                    trial_csc.resize(static_cast<std::size_t>(m)*k);
                    trial_columns.resize(k);
                    trial_inverse.resize(k);
                    trial_d.resize(k);
                    trial_signs.resize(k);
                    for (int j=0; j<k; ++j) {
                        trial_columns[j]=trial_csc.data()+static_cast<std::size_t>(j)*m;
                    }
                    if (active.back()-active.front()+1==m) {
                        dense::extract_packed_panel(m,k,trial_columns.data(),values,front.origin+active.front());
                    } else {
                        for (int r=0;r<m;++r) {
                            for (int j=0;j<k && j<=r;++j) {
                                trial_columns[j][r-j]=at(active[r],active[j]);
                            }
                        }
                    }
                    bool valid=dense::factor_normalized_panel(m,k,trial_columns.data(),
                        trial_inverse.data(),trial_d.data(),trial_signs.data(),factor.rank_tolerance);
                    if (valid) {
                        // Each completed column represents the exact signed
                        // scalar pivot before any subsequent elimination.
                        // Commit the stable prefix even if a later threshold
                        // fails; the unused trial columns have no side effects.
                        int accepted=0;
                        for (int j=0;j<k;++j) {
                            const double root=trial_columns[j][0];
                            const double d=std::abs(trial_d[j]);
                            double maximum=d;
                            bool stable=std::isfinite(d) && d>factor.rank_tolerance;
                            for (int r=j+1;r<m && stable;++r) {
                                const double c=trial_columns[j][r-j];
                                const double coupling=c*root;
                                stable=std::isfinite(coupling) &&
                                    (std::isfinite(c));
                                maximum=std::max(maximum,std::abs(coupling));
                            }
                            if (!stable || d<factor.pivot_tolerance*maximum) { break; }
                            ++accepted;
                        }
                        k=accepted;
                        valid=k>0;
                    }
                    if (valid) {
                        ++normalized_accepted[owner];
                        normalized_pivots[owner]+=k;
                        // Store normalized W directly, or unit-lower L for compatibility.
                        int first_shared=-1;
                        std::size_t shared_begin=0;
                        for (int j=0; j<k; ++j) {
                            PackedSymmetricPivot block;
                            block.size=1;
                            block.rows[0]=front.rows[active[j]];
                            block.diagonal[0]=trial_d[j];
                            block.normalized=true;
                            block.lower_begin=recorded_rows.size();
                            block.value_begin=recorded_values.size();
                            // Dense normalized columns are common. Detect
                            // explicit zeros in vector batches, then append the
                            // whole contiguous suffix without scalar push_back.
                            const double* begin=trial_columns[j]+1;
                            const double* end=begin+(m-j-1);
                            bool has_zero=false;
                            const double* q=begin;
#if defined(__AVX2__) && defined(__FMA__)
                            const __m256d zero=_mm256_setzero_pd();
                            for (;end-q>=4;q+=4) {
                                if (_mm256_movemask_pd(_mm256_cmp_pd(
                                        _mm256_loadu_pd(q),zero,_CMP_EQ_OQ))) {
                                    has_zero=true;
                                    break;
                                }
                            }
#endif
                            if (!has_zero) { has_zero=std::find(q,end,0.0)!=end; }
                            if (!has_zero) {
                                recorded_values.insert(recorded_values.end(),begin,end);
                            } else {
                                for (int r=j+1; r<m; ++r) {
                                    const double l=trial_columns[j][r-j];
                                    if (l!=0.0) {
                                        recorded_values.push_back(l);
                                    }
                                }
                            }
                            block.lower_count=recorded_values.size()-block.value_begin;
                            if (block.lower_count==static_cast<std::size_t>(m-j-1)) {
                                if (first_shared==-1) {
                                    first_shared=j+1;
                                    shared_begin=recorded_rows.size();
                                    for (int r=j+1;r<m;++r) { recorded_rows.push_back(front.rows[active[r]]); }
                                }
                                block.lower_begin=shared_begin+static_cast<std::size_t>(j+1-first_shared);
                            } else {
                                for (int r=j+1;r<m;++r) {
                                    if (trial_columns[j][r-j]!=0.0) {
                                        recorded_rows.push_back(front.rows[active[r]]);
                                    }
                                }
                            }
                            owner_records.blocks.push_back(block);
                            ++fast_pivots[owner];
                        }
                        // C21 is already normalized: no L/R materialization.
                        shared_columns.resize(k);
                        for (int j=0;j<k;++j) { shared_columns[j]=trial_columns[j]+k-j; }
                        const int count=m-k;
                        active.erase(active.begin(),active.begin()+k);
                        normalized_schur_flops[owner]+=static_cast<double>(count)*(count+1)*k;
                        if (profile) {
                            panel_build_s[owner]+=std::chrono::duration<double>(Clock::now()-started_trial).count();
                        }
                        const auto schur_started=profile ? Clock::now() : Clock::time_point{};
                        if (count>0) {
                            if (active.back()-active.front()+1==count) {
                                dense::rank_k_subtract_normalized(count,k,shared_columns.data(),
                                    values,front.origin+active.front(),shared_scratch,trial_signs.data());
                            } else {
                                // Delayed pivots leave holes in physical packed
                                // storage. Reuse the indexed Schur kernel with
                                // W and J*W rather than constructing unit L/R.
                                scaled_panel.resize(static_cast<std::size_t>(width)*k);
                                signed_panel.resize(static_cast<std::size_t>(width)*k);
                                for (int j=0;j<k;++j) {
                                    const auto base=static_cast<std::size_t>(j)*width;
                                    for (int r=0;r<count;++r) {
                                        const double w=shared_columns[j][r];
                                        scaled_panel[base+active[r]]=w;
                                        signed_panel[base+active[r]]=trial_signs[j]*w;
                                    }
                                }
                                dense::rank_k_ldlt_indexed_packed(front.origin,width,active,k,
                                    scaled_panel.data(),signed_panel.data(),values,&shared_scratch);
                            }
                        }
                        if (profile) {
                            schur_s[owner]+=std::chrono::duration<double>(Clock::now()-schur_started).count();
                        }
                        ++panels[owner];
                        {
                            cached_ids.fill(-1);
                            std::fill(cache_slot.begin(),cache_slot.end(),-1);
                            for (int r:active) { diagonal[r]=at(r,r); }
                        }
                        continue;
                    }
                    if (profile) {
                        panel_build_s[owner]+=std::chrono::duration<double>(Clock::now()-started_trial).count();
                    }
                }
            }

            const auto cache_refresh_started = profile ? Clock::now() : Clock::time_point{};
            refresh_candidates(eligible_count);
            if (profile) {
                cache_refresh_s[owner] +=
                    std::chrono::duration<double>(Clock::now()-cache_refresh_started).count();
            }

            const auto search_started = profile ? Clock::now() : Clock::time_point{};
            int pivots[2] = {-1, -1};
            int count = 1;

            // Most structural FE pivots need no global max-diagonal search.
            // Test the first fully summed candidate against the ENTIRE active
            // row (including delayed update variables), not only the panel.
            // If it fails, preserve the original exhaustive threshold search
            // and 2x2 fallback without changing either acceptance criterion.
            const std::size_t lookahead = std::min<std::size_t>(eligible_count,8);
            {
                // A delayed near-zero candidate may remain at the beginning
                // of active for many steps. Inspect a short lookahead instead
                // of re-running the exhaustive search every such iteration.
                for (std::size_t i = 0; i < lookahead; ++i) {
                    const int r = active[i];
                    const double magnitude = std::abs(current(r,r));
                    if (!(magnitude > factor.rank_tolerance)) { continue; }
                    double maximum = magnitude;
                    for (int c : active) {
                        maximum = std::max(maximum,std::abs(current(r,c)));
                        if (magnitude < factor.pivot_tolerance*maximum) { break; }
                    }
                    if (magnitude >= factor.pivot_tolerance*maximum) {
                        pivots[0] = r;
                        ++fast_pivots[owner];
                        break;
                    }
                }
            }
            if (pivots[0] == -1) {
                ++fallback_searches[owner];
                double best = factor.rank_tolerance;
                // All lookahead candidates have already failed the same
                // rank/threshold test against the unchanged active row.
                // Only search the remaining candidates for a 1x1 pivot.
                // The subsequent 2x2 search still considers every candidate.
                for (std::size_t i = lookahead; i < eligible_count; ++i) {
                    const int r = active[i];
                    const double magnitude = std::abs(current(r,r));
                    if (!(magnitude > best)) { continue; }
                    double maximum = 0.0;
                    for (int c : active) {
                        maximum = std::max(maximum, std::abs(current(r,c)));
                        // The maximum can only grow: a rejected candidate
                        // cannot recover during the rest of the row scan.
                        if (magnitude < factor.pivot_tolerance * maximum) { break; }
                    }
                    if (magnitude >= factor.pivot_tolerance * maximum) {
                        pivots[0] = r;
                        best = magnitude;
                    }
                }
            }

            // A sufficiently stable 2x2 block handles zero-diagonal saddle
            // systems without perturbations or a positive-definiteness guess.
            if (pivots[0] == -1 && eligible_count >= 2) {
                int a = -1, b = -1;
                double strongest = 0.0;
                for (std::size_t i = 0; i < eligible_count; ++i) {
                    for (std::size_t j = 0; j < i; ++j) {
                        const double value = std::abs(current(active[i], active[j]));
                        if (value > strongest) {
                            strongest = value;
                            a = active[j];
                            b = active[i];
                        }
                    }
                }
                if (a != -1 && strongest > factor.rank_tolerance) {
                    const double scale = std::max({
                        std::abs(current(a,a)), strongest, std::abs(current(b,b))});
                    const double d0 = current(a,a) / scale;
                    const double d1 = current(b,b) / scale;
                    const double off = current(a,b) / scale;
                    const double det = d0*d1 - off*off;
                    const double radius = std::hypot(0.5*(d0-d1),off);
                    const double center = 0.5*(d0+d1);
                    const double large = center >= 0.0 ? center+radius : center-radius;
                    const double small = large != 0.0 ? det/large : 0.0;
                    double growth = 0.0;
                    if (std::min(std::abs(large), std::abs(small)) * scale >
                        factor.rank_tolerance) {
                        for (int r : active) {
                            if (r == a || r == b) { continue; }
                            const double x = current(r,a) / scale;
                            const double y = current(r,b) / scale;
                            growth = std::max({
                                growth, std::abs((x*d1-y*off)/det),
                                std::abs((y*d0-x*off)/det)});
                        }
                        if (growth <= 1.0/factor.pivot_tolerance) {
                            count = 2;
                            pivots[0] = a;
                            pivots[1] = b;
                        }
                    }
                }
            }
            if (profile) {
                search_s[owner] += std::chrono::duration<double>(Clock::now()-search_started).count();
            }
            if (pivots[0] == -1) { break; }

            // Includes forming the pivot block, computing factor multipliers,
            // appending the L/R panel and writing per-pivot multiplier records.
            const auto panel_build_started = profile ? Clock::now() : Clock::time_point{};
            PackedSymmetricPivot block;
            block.size = count;
            block.lower_begin = recorded_rows.size();
            block.value_begin = recorded_values.size();
            for (int p = 0; p < count; ++p) {
                block.rows[p] = front.rows[pivots[p]];
                for (int q = 0; q < count; ++q) {
                    block.diagonal[2*p+q] = current(pivots[p],pivots[q]);
                }
            }
            dense::NormalizedDiagonal storage_block;
            block.normalized=dense::normalized_diagonal(count,block.diagonal,storage_block);
            const double scale = count == 1 ? std::abs(block.diagonal[0]) :
                std::max({std::abs(block.diagonal[0]),
                          std::abs(block.diagonal[1]), std::abs(block.diagonal[3])});
            const double a = block.diagonal[0] / scale;
            const double b = block.diagonal[1] / scale;
            const double d = block.diagonal[3] / scale;
            const double det = count == 1 ? a : a*d-b*b;

            // Make room for the new scalar columns. current() still sees only
            // previously accepted pivots until panel.rank is incremented.
            const int base_rank = panel.rank;
            panel.append(count);
            for (int c : active) {
                const auto base = static_cast<std::size_t>(base_rank) * width;
                panel.right[base+c] = current(pivots[0],c);
                if (count == 2) {
                    panel.right[base+width+c] = current(pivots[1],c);
                }
            }
            for (int r : active) {
                if (r == pivots[0] || (count == 2 && r == pivots[1])) { continue; }
                // Symmetric pivot-to-row couplings were already evaluated
                // above for the panel's right factor. Reuse them instead of
                // recomputing current() and its rank-dependent dot product.
                const double x = panel.right[base_rank * static_cast<std::size_t>(width) + r] / scale;
                const double y = count == 2
                    ? panel.right[(base_rank + 1) * static_cast<std::size_t>(width) + r] / scale
                    : 0.0;
                const std::array<double,2> lower = count == 1 ?
                    std::array<double,2>{x/det, 0.0} :
                    std::array<double,2>{(x*d-y*b)/det, (y*a-x*b)/det};
                if (lower[0] != 0.0 || lower[1] != 0.0) {
                    const auto base = static_cast<std::size_t>(base_rank) * width;
                    panel.left[base+r] = lower[0];
                    if (count == 2) { panel.left[base+width+r] = lower[1]; }
                    recorded_rows.push_back(front.rows[r]);
                    if (block.normalized) {
                        const auto& b=storage_block.b;
                        recorded_values.push_back(lower[0]*b[0]+lower[1]*b[2]);
                        if (count==2) { recorded_values.push_back(lower[0]*b[1]+lower[1]*b[3]); }
                    } else {
                        recorded_values.push_back(lower[0]);
                        if (count==2) { recorded_values.push_back(lower[1]); }
                    }
                }
            }
            panel.rank += count;
            if (profile) {
                panel_build_s[owner] +=
                    std::chrono::duration<double>(Clock::now()-panel_build_started).count();
            }

            const auto bookkeeping_started = profile ? Clock::now() : Clock::time_point{};
            active.erase(std::remove_if(active.begin(), active.end(), [&](int r) {
                return r == pivots[0] || (count == 2 && r == pivots[1]);
            }),active.end());
            {
                for (int p=0;p<count;++p) {
                    const int slot=cache_slot[pivots[p]];
                    if (slot>=0) {
                        cached_ids[slot]=-1;
                        cache_slot[pivots[p]]=-1;
                    }
                }
            }
            if (profile) {
                pivot_bookkeeping_s[owner] +=
                    std::chrono::duration<double>(Clock::now()-bookkeeping_started).count();
            }

            const auto cache_apply_started = profile ? Clock::now() : Clock::time_point{};
            apply_new_pivots_to_cache(base_rank,count);
            if (profile) {
                cache_apply_s[owner] +=
                    std::chrono::duration<double>(Clock::now()-cache_apply_started).count();
            }

            const auto record_started = profile ? Clock::now() : Clock::time_point{};
            block.lower_count = recorded_rows.size() - block.lower_begin;
            owner_records.blocks.push_back(block);
            if (profile) {
                pivot_bookkeeping_s[owner] +=
                    std::chrono::duration<double>(Clock::now()-record_started).count();
            }
        }
        flush();

        // Root check and inter-front Schur contribution packaging/inheritance.
        // Includes allocations, active-index mapping and triangular copying.
        const auto contribution_started = profile ? Clock::now() : Clock::time_point{};
        if (symbolic.parent[owner] == -1) {
            double maximum = 0.0;
            for (int r : active) {
                for (int c : active) {
                    maximum = std::max(maximum, std::abs(at(r,c)));
                }
            }
            if (maximum > factor.rank_tolerance) {
                throw std::runtime_error(
                    "Unresolved nonzero root block: reduce rank/pivot tolerance; rank is not certified");
            }
        } else {
            auto& output = contributions[owner];
            for (int r : active) {
                output.rows.push_back(front.rows[r]);
                if (front.rows[r] <= owner) { ++delays[owner]; }
            }
            // Any contiguous tail can travel by ownership transfer. A parent
            // that assembles it by extend-add reads the live origin directly.
            if (!active.empty() &&
                active.size() == static_cast<std::size_t>(width - active.front()) &&
                front.origin + active.front() <= front.stride/2) {
                const auto move_started = profile ? Clock::now() : Clock::time_point{};
                output.origin = front.origin + active.front();
                output.stride = front.stride;
                output.values = std::move(front.values);
                if (profile) {
                    contribution_move_s[owner] += std::chrono::duration<double>(
                        Clock::now()-move_started).count();
                    ++contribution_moved_fronts[owner];
                }
            } else {
                const auto copy_started = profile ? Clock::now() : Clock::time_point{};
                output.stride = static_cast<int>(active.size());
                output.values.reserve(active.size() * (active.size()+1) / 2);
                if (!active.empty()) {
                    // Active indices are sorted. For each output row, the
                    // source lies entirely below the physical diagonal.
                    // Avoid repeated max/min in at() for every copied entry.
                    const int first_active = active.front();
                    const bool contiguous =
                        static_cast<std::size_t>(active.back()-first_active+1) == active.size();
                    // Build contiguous active-column runs once, not once per
                    // output row. Delayed pivots typically introduce a few
                    // holes into otherwise dense suffixes. Use bulk copies for
                    // those runs without materializing or zeroing a second front.
                    std::vector<std::size_t> run_ends;
                    if (!contiguous) {
                        for (std::size_t c=1;c<active.size();++c) {
                            if (active[c]!=active[c-1]+1) { run_ends.push_back(c); }
                        }
                        run_ends.push_back(active.size());
                    }
                    for (std::size_t r=0; r<active.size(); ++r) {
                        const std::size_t physical = static_cast<std::size_t>(
                            front.origin+active[r]);
                        const double* row = values +
                            physical*(physical+1)/2 + front.origin;
                        if (contiguous) {
                            output.values.insert(
                                output.values.end(), row+first_active,
                                row+first_active+r+1);
                        } else {
                            std::size_t c=0;
                            for (std::size_t run_end : run_ends) {
                                const std::size_t end=std::min(run_end,r+1);
                                const double* begin=row+active[c];
                                if (end-c==1) {
                                    output.values.push_back(*begin);
                                } else {
                                    output.values.insert(output.values.end(),begin,begin+(end-c));
                                }
                                c=end;
                                if (c==r+1) { break; }
                            }
                        }
                    }
                }
                if (profile) {
                    contribution_copy_s[owner] += std::chrono::duration<double>(
                        Clock::now()-copy_started).count();
                    contribution_copy_entries[owner] += active.size()*(active.size()+1)/2;
                }
            }
        }
        if (profile) {
            contribution_s[owner] +=
                std::chrono::duration<double>(Clock::now()-contribution_started).count();
            front_s[owner] = std::chrono::duration<double>(Clock::now()-started).count();
        }
    };

    auto run_nodes=[&](const int* nodes,int count) {
        for (int p=0;p<count;++p) {
            if (failed.load(std::memory_order_relaxed)) { return; }
            process(nodes ? nodes[p] : p);
        }
    };
    driver.execute(factor.threads,true,run_nodes);

    const auto finalize_started = profile ? Clock::now() : Clock::time_point{};
    // Finalize the pivot headers in postorder. Parallel fronts pack their
    // private multiplier buffers into disjoint postorder intervals.
    std::size_t block_total = 0, row_total = 0, value_total = 0;
    for (const auto& record : records) {
        block_total += record.blocks.size();
        row_total += record.lower_rows.size();
        value_total += record.lower_values.size();
    }
    factor.packed_blocks.reserve(block_total);
    const bool prepare_solve=!serial && value_total>=engine::min_parallel_solve_values;
    std::vector<int> pivot_owners;
    if (prepare_solve) { pivot_owners.reserve(block_total); }
    std::vector<std::size_t> row_offsets, value_offsets;
    if (!serial) {
        row_offsets.resize(n);
        value_offsets.resize(n);
        std::vector<int> pack_owners;
        pack_owners.reserve(front_groups.count);
        std::size_t row_cursor=0, value_cursor=0;
        for (int owner : symbolic.postorder) {
            const auto& record=records[owner];
            row_offsets[owner]=row_cursor;
            value_offsets[owner]=value_cursor;
            row_cursor+=record.lower_rows.size();
            value_cursor+=record.lower_values.size();
            if (!record.lower_rows.empty() || !record.lower_values.empty()) {
                pack_owners.push_back(owner);
            }
        }
        // Each job initializes a disjoint interval; no serial zero-fill.
        factor.packed_lower_rows.resize(row_total);
        factor.packed_lower_values.resize(value_total);
        auto* const target_rows=factor.packed_lower_rows.data();
        auto* const target_values=factor.packed_lower_values.data();
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic,4) num_threads(factor.threads)
#endif
        for (int p=0; p<static_cast<int>(pack_owners.size()); ++p) {
            const int owner=pack_owners[p];
            auto& record=records[owner];
            if (!record.lower_rows.empty()) {
                std::copy(record.lower_rows.begin(),record.lower_rows.end(),
                          target_rows+row_offsets[owner]);
            }
            if (!record.lower_values.empty()) {
                std::copy(record.lower_values.begin(),record.lower_values.end(),
                          target_values+value_offsets[owner]);
            }
            memory::UninitializedIndices{}.swap(record.lower_rows);
            memory::UninitializedValues{}.swap(record.lower_values);
        }
    }
    for (int owner : symbolic.postorder) {
        factor.fast_path_pivots += fast_pivots[owner];
        factor.normalized_panel_pivots += normalized_pivots[owner];
        factor.fallback_searches += fallback_searches[owner];
        factor.relaxed_groups += relaxed_groups[owner];
        factor.delayed_candidates += delays[owner];
        factor.maximum_front = std::max(factor.maximum_front, widths[owner]);
        factor.blocked_panels += panels[owner];
        factor.grouped_fronts += groups[owner];
        const auto& record = records[owner];
        const std::size_t row_offset = serial ? 0 : row_offsets[owner];
        const std::size_t value_offset = serial ? 0 : value_offsets[owner];
        for (auto block : record.blocks) {
            block.lower_begin += row_offset;
            block.value_begin += value_offset;
            factor.rank += block.size;
            if (block.size == 1) {
                factor.minimum_pivot = std::min(
                    factor.minimum_pivot,std::abs(block.diagonal[0]));
                if (block.diagonal[0] > 0.0) { ++factor.positive_directions; }
                else { ++factor.negative_directions; }
            } else {
                ++factor.two_by_two_pivots;
                const double scale = std::max({
                    std::abs(block.diagonal[0]),std::abs(block.diagonal[1]),
                    std::abs(block.diagonal[3])});
                const double a = block.diagonal[0]/scale;
                const double b = block.diagonal[1]/scale;
                const double d = block.diagonal[3]/scale;
                const double center = 0.5*(a+d);
                const double radius = std::hypot(0.5*(a-d),b);
                const double large = center >= 0.0 ? center+radius : center-radius;
                const double small = (a*d-b*b)/large;
                if (large > 0.0) { ++factor.positive_directions; }
                else { ++factor.negative_directions; }
                if (small > 0.0) { ++factor.positive_directions; }
                else { ++factor.negative_directions; }
                factor.minimum_pivot = std::min({
                    factor.minimum_pivot,std::abs(large)*scale,std::abs(small)*scale});
            }
            factor.packed_blocks.push_back(block);
            if (prepare_solve) { pivot_owners.push_back(owner); }
        }
    }
    if (factor.rank == 0) { factor.minimum_pivot = 0.0; }
    if (profile) {
        const double factor_pack_s =
            std::chrono::duration<double>(Clock::now()-finalize_started).count();
        auto sum = [](const std::vector<double>& xs) {
            return std::accumulate(xs.begin(),xs.end(),0.0);
        };
        // A residual bin is computed only from disjoint measurement intervals.
        // It contains front traversal, uninstrumented work and timer overhead,
        // not additional factorization time. This is CPU-time-like work when
        // fronts execute concurrently; individual phase sums may overlap.
        const double measured = sum(assembly_s)+sum(search_s)+sum(schur_s)+
            sum(setup_s)+sum(cache_refresh_s)+sum(cache_apply_s)+
            sum(panel_build_s)+sum(pivot_bookkeeping_s)+sum(contribution_s);
        const double unattributed = sum(front_s)-measured;
        const auto sum_count = [](const std::vector<std::size_t>& xs) {
            return std::accumulate(xs.begin(),xs.end(),std::size_t{0});
        };
        std::fprintf(stderr,
            "FEMF_LDLT_PROFILE fronts=%zu relaxed=%zu fast_pivots=%zu fallback_searches=%zu "
            "assembly_s=%.6f pivot_search_s=%.6f schur_s=%.6f total_front_s=%.6f "
            "front_setup_s=%.6f cache_refresh_s=%.6f cache_apply_s=%.6f "
            "panel_build_s=%.6f pivot_bookkeeping_s=%.6f contribution_s=%.6f "
            "unattributed_front_s=%.6f factor_pack_s=%.6f "
            "front_prepare_s=%.6f original_assemble_s=%.6f extend_add_s=%.6f "
            "contribution_copy_s=%.6f contribution_move_s=%.6f "
            "contribution_copy_entries=%zu contribution_moved_fronts=%zu "
            "front_row_union_s=%.6f front_zero_s=%.6f front_position_map_s=%.6f "
            "front_contained_sources=%zu front_merged_sources=%zu "
            "pivot_major_cache_rows=%zu simd_cache_apply_quads=%zu "
            "segmented_extend_add_sources=%zu segmented_extend_add_rows=%zu "
            "normalized_attempts=%zu normalized_accepted=%zu normalized_pivots=%zu normalized_schur_flops=%.0f "
            "(phase sums overlap with parallel work; subphases included in parent bins)\n",
            factor.grouped_fronts,factor.relaxed_groups,factor.fast_path_pivots,
            factor.fallback_searches,sum(assembly_s),sum(search_s),
            sum(schur_s),sum(front_s),sum(setup_s),sum(cache_refresh_s),
            sum(cache_apply_s),sum(panel_build_s),sum(pivot_bookkeeping_s),
            sum(contribution_s),unattributed,factor_pack_s,
            sum(front_prepare_s),sum(original_assemble_s),sum(extend_add_s),
            sum(contribution_copy_s),sum(contribution_move_s),
            sum_count(contribution_copy_entries),sum_count(contribution_moved_fronts),
            sum(front_row_union_s),sum(front_zero_s),sum(front_position_map_s),
            sum_count(front_contained_sources),sum_count(front_merged_sources),
            sum_count(pivot_major_cache_rows),
            sum_count(simd_cache_apply_quads),
            sum_count(segmented_extend_add_sources),
            sum_count(segmented_extend_add_rows),sum_count(normalized_attempts),
            sum_count(normalized_accepted),sum_count(normalized_pivots),sum(normalized_schur_flops));
    }
    if (prepare_solve) {
        auto plan=engine::make_solve_plan(symbolic,factor.threads,factor.packed_blocks.size(),
            [&](std::size_t i) { return pivot_owners[i]; },
            [&](std::size_t i) {
                const auto& block=factor.packed_blocks[i];
                return block.lower_count*block.size;
            });
        if (plan.parallel()) {
            // Validate actual factor dependencies rather than assuming that
            // symbolic variable IDs survived dynamic pivoting unchanged.
            // A deflated variable has no pivot and is zero in backward solve.
            const auto& blocks=factor.packed_blocks;
            std::vector<std::size_t> pivot_of(n,blocks.size());
            bool valid=true;
            for (std::size_t i=0;i<blocks.size();++i) {
                for (int j=0;j<blocks[i].size;++j) {
                    const int row=blocks[i].rows[j];
                    if (row<0 || row>=n || pivot_of[row]!=blocks.size()) {
                        valid=false; break;
                    }
                    pivot_of[row]=i;
                }
                if (!valid) { break; }
            }
            for (std::size_t i=blocks.size();valid && i>0;) {
                const auto bi=--i;
                const auto& block=blocks[bi];
                const int group=plan.unit_group[bi];
                auto count=block.lower_count;
                // Adjacent normalized panels share row suffixes. The next
                // block already validated that suffix in reverse traversal.
                if (count>0 && bi+1<blocks.size() &&
                    plan.unit_group[bi+1]==group &&
                    blocks[bi+1].lower_begin==block.lower_begin+1 &&
                    blocks[bi+1].lower_count==count-1) {
                    count=1;
                }
                for (std::size_t p=0;p<count;++p) {
                    const int row=factor.packed_lower_rows[block.lower_begin+p];
                    if (row<0 || row>=n) { valid=false; break; }
                    const auto target=pivot_of[row];
                    if (target==blocks.size()) { continue; }
                    const int target_group=plan.unit_group[target];
                    if (target<=bi || (target_group!=-1 && target_group!=group)) {
                        valid=false; break;
                    }
                }
            }
            // Conservative fallback if an unexpected dependency crosses a cut.
            if (valid) { factor.solve_plan=std::move(plan); }
        }
    }
    factor.ready = true;
}
} // namespace mf
