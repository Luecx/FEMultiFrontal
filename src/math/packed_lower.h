#pragma once

#include <cstddef>

namespace mf {

// Number of entries in a lower triangle with n rows, stored row by row
constexpr std::size_t packed_size(std::size_t n) { return n * (n + 1) / 2; }

/**
 * PackedLower: lower triangle, stored row by row without gaps
 *
 *        ├origin=2┤
 *                 c=0 c=1 c=2
 *        ┌───┐
 *        │ · │
 *        ├───┼───┐
 *        │ · │ · │
 *        ├───┼───╔═══╗
 *    r=0 │ · │ · ║ a ║
 *        ├───┼───║   ╚═══╗
 *    r=1 │ · │ · ║ b   c ║
 *        ├───┼───║       ╚═══╗
 *    r=2 │ · │ · ║ d   e   f ║
 *        └───┴───╚═══════════╝
 *
 *    data                row(0)      row(1)          row(2)
 *    ↓                   ↓           ↓               ↓
 *    ┌───┬───┬───┬───┬───┬───┬───┬───┬───┬───┬───┬───┬───┬───┬───┐
 *    │ · │ · │ · │ · │ · │ a │ · │ · │ b │ c │ · │ · │ d │ e │ f │
 *    └───┴───┴───┴───┴───┴───┴───┴───┴───┴───┴───┴───┴───┴───┴───┘
 *
 *    i = origin + r
 *    (r, c) = data[i * (i + 1) / 2 + origin + c]     for c <= r
 *
 * Entries marked · are already eliminated. The view does not own its memory.
 */
template<class T = double>
struct PackedLower {
    T*  data;
    int origin = 0;

    // Access by row, and by row and column with c <= r
    T* row(int r) const { return data + packed_size(static_cast<std::size_t>(origin + r)) + origin; }
    T& operator()(int r, int c) const { return row(r)[c]; }
};

// PackedLower{values, origin} takes the entry type from the pointer
template<class T>
PackedLower(T*, int) -> PackedLower<T>;

} // namespace mf
