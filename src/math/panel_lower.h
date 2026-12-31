#pragma once

#include <cstddef>

namespace mf {

/**
 * PanelLower: first columns of a lower triangle, with one pointer per column
 *
 *         c=0 c=1
 *        ┌───┐                    ┌───┬───┬───┬───┐
 *    r=0 │ a │          data[0] → │ a │ b │ c │ d │
 *        ├───┼───┐                └───┴───┴───┴───┘
 *    r=1 │ b │ e │                ┌───┬───┬───┐
 *    r=2 │ c │ f │      data[1] → │ e │ f │ g │
 *    r=3 │ d │ g │                └───┴───┴───┘
 *        └───┴───┘
 *
 *    (r, c) = data[c][r - c]     for c <= r
 *
 * Every column starts at its diagonal, as in a sparse factor. The columns can
 * lie anywhere in memory. The panel does not own its memory.
 */
template<class T = double>
struct PanelLower {
    T* const* data;
    int       rows;
    int       cols;

    // Column c from its diagonal on
    T* col(int c) const { return data[c]; }
    T& operator()(int r, int c) const { return col(c)[static_cast<std::ptrdiff_t>(r) - c]; }
};

} // namespace mf
