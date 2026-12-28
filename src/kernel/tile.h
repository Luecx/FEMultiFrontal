#pragma once

#include "math/finite.h"

#include <utility>

#if defined(__AVX2__) && defined(__FMA__)
#include <immintrin.h>

namespace mf::kernel {

// Block of Rows by 4*Vectors entries that is held in AVX2 registers during a
// rank-k update. Both sizes are template parameters, so that the compiler can
// unroll all loops. Load, update, check and store a tile in this order: a check
// between two stores makes GCC 11 and 13 spill the registers.
template<int Rows, int Vectors>
struct Tile {
    __m256d value[Rows][Vectors];

    // Row r starts at rows[r] + offset
    [[gnu::always_inline]] void load(const double* const* rows, int offset) {
        for (int r = 0; r < Rows; ++r) {
            for (int v = 0; v < Vectors; ++v) { value[r][v] = _mm256_loadu_pd(rows[r] + offset + 4 * v); }
        }
    }
    [[gnu::always_inline]] void store(double* const* rows, int offset) const {
        for (int r = 0; r < Rows; ++r) {
            for (int v = 0; v < Vectors; ++v) { _mm256_storeu_pd(rows[r] + offset + 4 * v, value[r][v]); }
        }
    }

    // Row r has its entries at rows[r][ids[0]], rows[r][ids[1]], ...
    [[gnu::always_inline]] void gather(const double* const* rows, const int* ids) {
        for (int v = 0; v < Vectors; ++v) {
            const __m128i id = _mm_loadu_si128(reinterpret_cast<const __m128i*>(ids + 4 * v));
            for (int r = 0; r < Rows; ++r) { value[r][v] = _mm256_i32gather_pd(rows[r], id, 8); }
        }
    }
    [[gnu::always_inline]] void scatter(double* const* rows, const int* ids) const {
        for (int r = 0; r < Rows; ++r) {
            alignas(32) double entry[4 * Vectors];
            for (int v = 0; v < Vectors; ++v) { _mm256_store_pd(entry + 4 * v, value[r][v]); }
            for (int i = 0; i < 4 * Vectors; ++i) { rows[r][ids[i]] = entry[i]; }
        }
    }

    // Subtract left(p, r) * right(p)[0 .. 4*Vectors) from row r for p = 0 .. k-1
    template<class Left, class Right>
    [[gnu::always_inline]] void subtract(int k, const Left& left, const Right& right) {
        for (int p = 0; p < k; ++p) {
            const double* const source = right(p);
            if constexpr (Rows == 1) {
                // Without a second row the loads need no registers of their own
                const __m256d a = _mm256_set1_pd(left(p, 0));
                for (int v = 0; v < Vectors; ++v) {
                    value[0][v] = _mm256_fnmadd_pd(a, _mm256_loadu_pd(source + 4 * v), value[0][v]);
                }
                continue;
            }
            __m256d b[Vectors];
            for (int v = 0; v < Vectors; ++v) { b[v] = _mm256_loadu_pd(source + 4 * v); }
            for (int r = 0; r < Rows; ++r) {
                const __m256d a = _mm256_set1_pd(left(p, r));
                for (int v = 0; v < Vectors; ++v) { value[r][v] = _mm256_fnmadd_pd(a, b[v], value[r][v]); }
            }
        }
    }

    [[gnu::always_inline]] bool finite() const {
        // Expanded at compile time instead of a loop, which some GCC versions
        // unroll too late to keep the tile in registers
        return [&]<int... I>(std::integer_sequence<int, I...>) {
            return all_finite(value[I / Vectors][I % Vectors]...);
        }(std::make_integer_sequence<int, Rows * Vectors>{});
    }
};

} // namespace mf::kernel
#endif
