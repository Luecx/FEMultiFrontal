#pragma once

#include <algorithm>
#include <array>
#include <cmath>

namespace mf::dense {

// D=B J B^T, where B=Q sqrt(abs(lambda)) and J is diagonal with
// entries +/-1. The original D remains available for diagnostics.
// inv is B^{-1}; arrays use row-major 2x2 layout even for scalar pivots.
struct NormalizedDiagonal {
    std::array<double,4> b{};
    std::array<double,4> inv{};
    std::array<double,2> signs{};
};

// Scale before computing the eigenvalues. Recover the smaller eigenvalue
// from the determinant rather than subtracting nearly equal eigenvalues.
inline bool normalized_diagonal(int size,const std::array<double,4>& d,
                                NormalizedDiagonal& out) {
    if (size==1) {
        const double r=std::sqrt(std::abs(d[0]));
        if (!(r>0.0) || !std::isfinite(r)) { return false; }
        out.b[0]=r;
        out.inv[0]=1.0/r;
        out.signs[0]=d[0]>0.0 ? 1.0 : -1.0;
        return std::isfinite(out.inv[0]);
    }
    const double scale=std::max({std::abs(d[0]),std::abs(d[1]),std::abs(d[3])});
    if (!(scale>0.0) || !std::isfinite(scale)) { return false; }
    const double a=d[0]/scale, b=d[1]/scale, c=d[3]/scale;
    const double center=0.5*(a+c);
    const double radius=std::hypot(0.5*(a-c),b);
    const double large=center>=0.0 ? center+radius : center-radius;
    if (large==0.0) { return false; }
    const double small=(a*c-b*b)/large;
    if (small==0.0 || !std::isfinite(small)) { return false; }

    // A scaled eigenvector of the large-magnitude eigenvalue. Choose the
    // longer of the equivalent representations to avoid cancellation.
    double q0=b,q1=large-a;
    if (std::hypot(large-c,b)>std::hypot(q0,q1)) { q0=large-c; q1=b; }
    const double norm=std::hypot(q0,q1);
    if (norm==0.0) { q0=1.0; q1=0.0; }
    else { q0/=norm; q1/=norm; }

    const double scale_root=std::sqrt(scale);
    const double r0=scale_root*std::sqrt(std::abs(large));
    const double r1=scale_root*std::sqrt(std::abs(small));
    if (!(r0>0.0 && r1>0.0) || !std::isfinite(r0) || !std::isfinite(r1)) { return false; }
    out.b={q0*r0,-q1*r1,q1*r0,q0*r1};
    out.inv={q0/r0,q1/r0,-q1/r1,q0/r1};
    out.signs={large>0.0?1.0:-1.0,small>0.0?1.0:-1.0};
    for (double x:out.inv) { if (!std::isfinite(x)) { return false; } }
    return true;
}

} // namespace mf::dense
