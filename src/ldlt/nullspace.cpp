#include "ldlt/nullspace.h"

#include "kernel/lapack/gesvj.h"
#include "kernel/lapack/householder.h"
#include "kernel/lapack/orthonormalize.h"
#include "pivot_factor.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <exception>
#include <new>
#include <random>
#include <stdexcept>
#include <string>

namespace mf {
namespace {
constexpr int extra_vectors   = 10;  // beyond the expected dimension
constexpr int minimum_spare   = 5;   // vectors that must not be null directions
constexpr int max_iterations  = 30;
constexpr int max_undecided   = 500; // preferred columns of the dense SVD
constexpr int lock_iterations = 3;  // to get there

// Pivot of the deflated variables, relative to the rank tolerance. Small, so that
// one iteration already separates the null directions from all others.
constexpr double deflated_pivot = 1e-6;

// Dense block of column vectors
struct Block {
    int n;
    int k = 0;
    std::vector<double> value = {};

    double*       col(int j)       { return value.data() + static_cast<std::size_t>(j) * n; }
    const double* col(int j) const { return value.data() + static_cast<std::size_t>(j) * n; }
    void resize(int columns) {
        k = columns;
        value.resize(static_cast<std::size_t>(n) * k);
    }
};

// Run body(j) for all columns. An exception must not leave the parallel region.
template<class Body>
void for_columns(int k, int threads, const Body& body) {
    std::exception_ptr failure;
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic) num_threads(threads) if (threads > 1)
#endif
    for (int j = 0; j < k; ++j) {
        try {
            body(j);
        } catch (...) {
#ifdef _OPENMP
#pragma omp critical(mf_nullspace_failure)
#endif
            { if (!failure) { failure = std::current_exception(); } }
        }
    }
    static_cast<void>(threads);
    if (failure) { std::rethrow_exception(failure); }
}

class InverseIteration {
public:
    explicit InverseIteration(const PivotFactor& factor)
        : factor_(factor), n_(factor.matrix->n), tolerance_(factor.rank_tolerance),
          deflated_(factor.deflated_variables()), x_{n_}, ax_{n_} {}

    Nullspace run() {
        Nullspace result;
        result.size = n_;
        append_random(std::min(n_, static_cast<int>(deflated_.size()) + extra_vectors));
        int previous = -1;
        while (x_.k > 0) {
            if (result.iterations == max_iterations) {
                throw std::runtime_error("Inverse iteration for the accurate rank did not converge");
            }
            ++result.iterations;
            step();

            // Large nullspace: finish most columns before the dense SVD
            if (undecided() > max_undecided) { lock(); }
            if (undecided() > max_undecided && result.iterations < lock_iterations) { continue; }
            project();

            // Without spare vectors there may be more null directions
            const int dimension = locked_ + static_cast<int>(zero_.size());
            if (x_.k < n_ && x_.k - dimension < minimum_spare) {
                append_random(std::min(n_ - x_.k, std::max(extra_vectors, x_.k / 2)));
                previous = -1;
                continue;
            }
            if (dimension == previous) {
                result.dimension = dimension;
                break;
            }
            previous = dimension;
        }
        extract(result);
        return result;
    }

private:
    const PivotFactor& factor_;
    int                n_;
    double             tolerance_;
    std::vector<int>   deflated_;
    std::mt19937_64    random_{1};
    Block              x_;  // orthonormal iterates
    Block              ax_; // S A S * x

    // The first columns of x are null directions on their own and do not take
    // part in further iterations. The rest is undecided. Only used for a large
    // nullspace, where it saves most of the work.
    int    locked_          = 0;
    double locked_residual_ = 0.0; // sum of squares
    double locked_value_    = 0.0; // largest residual

    std::vector<double> values_;  // singular values and vectors in the undecided span
    std::vector<double> vectors_;
    std::vector<int>    zero_;    // singular values at most the tolerance

    int undecided() const { return x_.k - locked_; }

    void append_random(int count) {
        const int first = x_.k;
        x_.resize(first + count);
        ax_.resize(first + count);
        for (int j = first; j < x_.k; ++j) {
            for (int i = 0; i < n_; ++i) {
                x_.col(j)[i] = static_cast<double>(random_() >> 11) * 0x1.0p-52 - 1.0;
            }
        }
    }

    // One inverse iteration for the undecided columns
    void step() {
        for_columns(undecided(), factor_.threads, [&](int c) {
            double* column = x_.col(locked_ + c);
            const auto z = factor_.solve_deflated({column, column + n_}, deflated_,
                                                  deflated_pivot * tolerance_);
            std::copy(z.begin(), z.end(), column);
            remove_locked(column);
        });
        // Remove the locked directions again from the orthonormal columns. The
        // inverse amplifies them so much that once is not enough.
        kernel::orthonormalize(n_, undecided(), x_.col(locked_), factor_.threads);
        if (locked_ > 0) {
            for_columns(undecided(), factor_.threads, [&](int c) { remove_locked(x_.col(locked_ + c)); });
            kernel::orthonormalize(n_, undecided(), x_.col(locked_), factor_.threads);
        }
        for_columns(undecided(), factor_.threads, [&](int c) {
            const double* column = x_.col(locked_ + c);
            std::vector<double> y(n_);
            for (int i = 0; i < n_; ++i) { y[i] = factor_.column_scale[i] * column[i]; }
            const auto z = factor_.matrix->multiply(y);
            for (int i = 0; i < n_; ++i) { ax_.col(locked_ + c)[i] = factor_.row_scale[i] * z[i]; }
        });
    }

    // Subtract the projection of y on the locked columns, twice for accuracy
    void remove_locked(double* y) const {
        for (int pass = 0; pass < 2; ++pass) {
            for (int j = 0; j < locked_; ++j) {
                const double* q = x_.col(j);
                kernel::qr_axpy(n_, -kernel::qr_dot(n_, q, y), q, y);
            }
        }
    }

    // Move columns with a tiny residual to the locked ones. All of them together
    // stay below a tenth of the tolerance, so they cannot change the count.
    void lock() {
        for (int j = locked_; j < x_.k; ++j) {
            const double square = kernel::qr_dot(n_, ax_.col(j), ax_.col(j));
            if (locked_residual_ + square > 0.01 * tolerance_ * tolerance_) { continue; }
            locked_residual_ += square;
            locked_value_ = std::max(locked_value_, std::sqrt(square));
            if (j != locked_) {
                std::swap_ranges(x_.col(j), x_.col(j) + n_, x_.col(locked_));
                std::swap_ranges(ax_.col(j), ax_.col(j) + n_, ax_.col(locked_));
            }
            ++locked_;
        }
    }

    // Singular values of S A S on the span of the undecided columns. They are
    // never smaller than those of the whole matrix, so no direction is counted
    // that is not there. Eigenvalues of the projected matrix do not have this
    // property: a positive and a negative one can cancel to zero.
    void project() {
        const int size = undecided();
        std::vector<double> image(ax_.col(locked_), ax_.col(locked_) + static_cast<std::size_t>(size) * n_);
        values_.resize(size);
        vectors_.resize(static_cast<std::size_t>(size) * size);
        kernel::gesvj(n_, size, image.data(), values_.data(), vectors_.data());
        zero_.clear();
        for (int j = 0; j < size; ++j) {
            if (values_[j] <= tolerance_) { zero_.push_back(j); }
        }
    }

    // Undo the scaling: S x is a null vector of A if x is one of S A S
    void extract(Nullspace& result) const {
        result.largest_zero = locked_value_;
        for (double magnitude : values_) {
            if (magnitude <= tolerance_) {
                result.largest_zero = std::max(result.largest_zero, magnitude);
            } else if (result.smallest_nonzero == 0.0 || magnitude < result.smallest_nonzero) {
                result.smallest_nonzero = magnitude;
            }
        }
        const int size = undecided();
        result.basis.assign(static_cast<std::size_t>(n_) * result.dimension, 0.0);
        for (int j = 0; j < result.dimension; ++j) {
            double* out = result.basis.data() + static_cast<std::size_t>(j) * n_;
            if (j < locked_) {
                std::copy_n(x_.col(j), n_, out);
            } else {
                const double* weight = vectors_.data() + static_cast<std::size_t>(zero_[j - locked_]) * size;
                for (int c = 0; c < size; ++c) { kernel::qr_axpy(n_, weight[c], x_.col(locked_ + c), out); }
            }
            for (int i = 0; i < n_; ++i) { out[i] *= factor_.column_scale[i]; }
        }
        kernel::orthonormalize(n_, result.dimension, result.basis.data(), factor_.threads);
    }
};
} // namespace

Nullspace find_nullspace(const PivotFactor& factor) {
    if (!factor.ready || factor.kind != PivotFactor::Kind::Symmetric) {
        throw std::runtime_error("The accurate rank needs an LDLT factor");
    }
    try {
        const auto begin = std::chrono::steady_clock::now();
        auto result = InverseIteration(factor).run();
        result.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - begin).count();
        return result;
    } catch (const std::bad_alloc&) {
        throw std::runtime_error("Not enough memory for the accurate rank: the first estimate has " +
                                 std::to_string(factor.matrix->n - factor.rank) + " null directions of length " +
                                 std::to_string(factor.matrix->n));
    }
}

} // namespace mf
