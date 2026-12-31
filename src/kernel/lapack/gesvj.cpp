#include "kernel/lapack/gesvj.h"

#include "kernel/lapack/householder.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <stdexcept>

namespace mf::kernel {
namespace {
// Replace columns x, y by c*x - s*y, s*x + c*y
void rotate(int n, double* x, double* y, double c, double s) {
    for (int i = 0; i < n; ++i) {
        const double a = x[i];
        const double b = y[i];
        x[i] = c * a - s * b;
        y[i] = s * a + c * b;
    }
}
} // namespace

void gesvj(int m, int n, double* a, double* s, double* v) {
    const auto col = [=](double* x, int rows, int j) { return x + static_cast<std::size_t>(j) * rows; };
    std::fill_n(v, static_cast<std::size_t>(n) * n, 0.0);
    for (int i = 0; i < n; ++i) { col(v, n, i)[i] = 1.0; }

    constexpr double orthogonal = 1e-14; // cosine between two columns
    constexpr int max_sweeps = 60;
    for (int sweep = 0; ; ++sweep) {
        bool rotated = false;
        for (int p = 0; p < n; ++p) {
            for (int q = p + 1; q < n; ++q) {
                double* x = col(a, m, p);
                double* y = col(a, m, q);
                const double xx = qr_dot(m, x, x);
                const double yy = qr_dot(m, y, y);
                const double xy = qr_dot(m, x, y);
                if (!std::isfinite(xx + yy)) { throw std::runtime_error("Nonfinite matrix in the Jacobi SVD"); }
                if (std::abs(xy) <= orthogonal * std::sqrt(xx) * std::sqrt(yy)) { continue; }
                rotated = true;
                const double theta = (yy - xx) / (2.0 * xy);
                const double t = std::copysign(1.0, theta) / (std::abs(theta) + std::hypot(theta, 1.0));
                const double c = 1.0 / std::hypot(t, 1.0);
                rotate(m, x, y, c, t * c);
                rotate(n, col(v, n, p), col(v, n, q), c, t * c);
            }
        }
        if (!rotated) { break; }
        if (sweep == max_sweeps) { throw std::runtime_error("The Jacobi SVD did not converge"); }
    }
    for (int j = 0; j < n; ++j) { s[j] = std::sqrt(qr_dot(m, col(a, m, j), col(a, m, j))); }
}

} // namespace mf::kernel
