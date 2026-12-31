// All methods write their measurements into the same struct, with any number of threads
#include "femf/factor.h"
#include "femf/general_matrix.h"
#include "femf/ordering.h"
#include "femf/profile.h"

#include <cmath>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace {
void require(bool ok, const char* message) {
    if (!ok) { throw std::runtime_error(message); }
}

// Lower triangle of the 5-point stencil on a square grid
mf::Matrix grid(int size) {
    mf::Matrix a;
    a.n = size * size;
    a.ptr.push_back(0);
    for (int c = 0; c < a.n; ++c) {
        a.row.push_back(c);
        a.value.push_back(4.5);
        if (c % size + 1 < size) { a.row.push_back(c + 1); a.value.push_back(-1.0); }
        if (c + size < a.n) { a.row.push_back(c + size); a.value.push_back(-1.0); }
        a.ptr.push_back(a.row.size());
    }
    return a;
}

void check(mf::Factorization type, int threads) {
    using mf::Phase;
    const auto a = grid(60);
    mf::Profile profile;
    const auto order    = mf::nested_dissection(a, threads, &profile);
    const auto permuted = a.permute(order);
    const auto symbolic = mf::Symbolic::analyze(permuted, threads);
    const std::vector<double> rhs(a.n, 1.0);

    mf::FactorOptions options;
    options.type    = type;
    options.threads = threads;
    mf::Factor plain, measured;
    plain.factorize(permuted, symbolic, options);
    options.profile = &profile;
    measured.factorize(permuted, symbolic, options);

    require(plain.solve(rhs) == measured.solve(rhs), "The profile changed the result");
    require(profile.seconds(Phase::Coarsen) > 0.0, "No time for the ordering");
    require(profile.seconds(Phase::OriginalEntries) > 0.0, "No time for the original entries");
    require(profile.seconds(Phase::ExtendAdd) > 0.0, "No time for the children");
    require(profile.seconds(Phase::Schur) > 0.0, "No time for the Schur complement");
    require(profile.seconds(Phase::Compression) == 0.0, "Time for a phase of QR");
    if (type == mf::Factorization::LDLT) {
        require(profile.count(mf::Counter::BatchAccepted) > 0, "No accepted batch counted");
    }
}
} // namespace

int main() {
    try {
        for (int threads : {1, 4}) {
            for (auto type : {mf::Factorization::LLT, mf::Factorization::LDLT, mf::Factorization::LU}) { check(type, threads); }
        }
        for (int i = 0; i < static_cast<int>(mf::Phase::Count); ++i) {
            require(*mf::Profile::name(static_cast<mf::Phase>(i)) != '\0', "Phase without a name");
        }
        for (int i = 0; i < static_cast<int>(mf::Counter::Count); ++i) {
            require(*mf::Profile::name(static_cast<mf::Counter>(i)) != '\0', "Counter without a name");
        }
    } catch (const std::exception& error) {
        std::cerr << "FAIL: " << error.what() << '\n';
        return 1;
    }
    std::cout << "PASS: profile\n";
}
