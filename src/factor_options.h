#pragma once
#include <cstddef>

namespace mf {
enum class Factorization { LLT, LDLT, LU, QR };
inline constexpr double default_pivot_tolerance = 0.01;
inline constexpr double default_rank_tolerance = 1e-9;

struct FactorOptions {
    Factorization type=Factorization::LDLT;
    int threads=1;
    int block_size=0;     // automatic: LLT 128, LDLT 64
    int supernode_size=0; // automatic: LLT follows block size, LDLT 96
    double rank_tolerance=default_rank_tolerance;
    double pivot_tolerance=default_pivot_tolerance;
    // LDLT only: determine the rank with inverse iteration after factorizing
    // instead of counting the pivots. Also provides Factor::nullspace().
    bool accurate_rank=false;
};

struct FactorStatistics {
    int rank=0;
    int positive_directions=0;
    int negative_directions=0;
    int two_by_two_pivots=0;
    std::size_t delayed_candidates=0;
    std::size_t maximum_front=0;
    std::size_t fronts=0;
    double minimum_pivot=0.0;
    std::size_t normalized_panel_pivots=0, blocked_panels=0, relaxed_groups=0;
    std::size_t fast_path_pivots=0, fallback_searches=0;
    std::size_t solve_tasks=0;
    int estimated_rank=0; // LDLT: number of pivots, QR: diagnostic only
};
} // namespace mf
