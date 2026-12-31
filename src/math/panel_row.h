#pragma once

#include <cstddef>

namespace mf {

/**
 * PanelRow: dense block inside a larger matrix, stored row by row
 *
 *        ├── stride = 4 ─┤
 *             c=0 c=1
 *        ┌───┬───┬───┬───┐
 *        │ · │ · │ · │ · │
 *        ├───╔═══╤═══╗───┤
 *    r=0 │ · ║ a │ d ║ · │
 *    r=1 │ · ║ b │ e ║ · │
 *    r=2 │ · ║ c │ f ║ · │
 *        ├───╚═══╧═══╝───┤
 *        │ · │ · │ · │ · │
 *        └───┴───┴───┴───┘
 *
 *    data = row(0)   row(1)          row(2)
 *    ↓               ↓               ↓
 *    ┌───┬───┬───┬───┬───┬───┬───┬───┬───┬───┬───┬───┐
 *    │ a │ d │ · │ · │ b │ e │ · │ · │ c │ f │ · │ · │
 *    └───┴───┴───┴───┴───┴───┴───┴───┴───┴───┴───┴───┘
 *    ├ cols ─┤       ┆
 *    ├─── stride ────┤
 *
 *    (r, c) = data[r * stride + c]
 *
 * The panel does not own its memory. Entries marked · belong to the larger
 * matrix.
 */
template<class T = double>
struct PanelRow {
    T*  data;
    int rows;
    int cols;
    int stride;

    T* row(int r) const { return data + static_cast<std::size_t>(r) * stride; }
    T& operator()(int r, int c) const { return row(r)[c]; }
};

} // namespace mf
