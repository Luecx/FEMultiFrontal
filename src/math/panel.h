#pragma once

#include <cstddef>

namespace mf {

/**
 * Panel: dense block inside a larger matrix, stored column by column
 *
 *             c=0 c=1
 *        ┌───┬───┬───┬───┐  ┬
 *        │ · │ · │ · │ · │  │
 *        ├───╔═══╤═══╗───┤  │
 *    r=0 │ · ║ a │ d ║ · │  │
 *    r=1 │ · ║ b │ e ║ · │  │ stride = 5
 *    r=2 │ · ║ c │ f ║ · │  │
 *        ├───╚═══╧═══╝───┤  │
 *        │ · │ · │ · │ · │  │
 *        └───┴───┴───┴───┘  ┴
 *
 *    data = col(0)       col(1)
 *    ↓                   ↓
 *    ┌───┬───┬───┬───┬───┬───┬───┬───┬───┬───┐
 *    │ a │ b │ c │ · │ · │ d │ e │ f │ · │ · │
 *    └───┴───┴───┴───┴───┴───┴───┴───┴───┴───┘
 *    ├── rows ───┤       ┆
 *    ├───── stride ──────┤
 *
 *    (r, c) = data[c * stride + r]
 *
 * The panel does not own its memory. Entries marked · belong to the larger
 * matrix.
 */
template<class T = double>
struct Panel {
    T*  data;
    int rows;
    int cols;
    int stride;

    T* col(int c) const { return data + static_cast<std::size_t>(c) * stride; }
    T& operator()(int r, int c) const { return col(c)[r]; }
};

} // namespace mf
