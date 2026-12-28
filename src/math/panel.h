#pragma once

#include <cstddef>

namespace mf {

// View of a dense block whose columns lie one after the other in memory,
// stride entries apart
template<class T = double>
struct Panel {
    T*  data;
    int rows;
    int cols;
    int stride;

    T* col(int c) const { return data + static_cast<std::size_t>(c) * stride; }
    T& operator()(int r, int c) const { return col(c)[r]; }
};

// View of a dense block whose rows lie one after the other in memory, stride
// entries apart
template<class T = double>
struct RowPanel {
    T*  data;
    int rows;
    int cols;
    int stride;

    T* row(int r) const { return data + static_cast<std::size_t>(r) * stride; }
    T& operator()(int r, int c) const { return row(r)[c]; }
};

// View of a dense block with one pointer per column. The columns of a sparse
// factor have different lengths and therefore no common stride.
template<class T = double>
struct ColumnPanel {
    T* const* data;
    int       rows;
    int       cols;

    T* col(int c) const { return data[c]; }
    T& operator()(int r, int c) const { return col(c)[r]; }
};

} // namespace mf
