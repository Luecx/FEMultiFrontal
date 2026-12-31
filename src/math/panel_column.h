#pragma once

namespace mf {

/**
 * PanelColumn: dense block with one pointer per column
 *
 *         c=0 c=1
 *        ┌───┬───┐                ┌───┬───┬───┐
 *    r=0 │ a │ d │      data[0] → │ a │ b │ c │
 *    r=1 │ b │ e │                └───┴───┴───┘
 *    r=2 │ c │ f │                ┌───┬───┬───┐
 *        └───┴───┘      data[1] → │ d │ e │ f │
 *                                 └───┴───┴───┘
 *
 *    (r, c) = data[c][r]
 *
 * The columns can lie anywhere in memory, there is no common stride. The panel
 * does not own its memory.
 */
template<class T = double>
struct PanelColumn {
    T* const* data;
    int       rows;
    int       cols;

    T* col(int c) const { return data[c]; }
    T& operator()(int r, int c) const { return col(c)[r]; }
};

} // namespace mf
