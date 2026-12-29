/**
 * @file blas3.cpp
 * @brief Regression tests for the signed syrk and gemmt updates.
 *
 * Covers both signs of D, negative/positive corrections, 2x2 rank columns,
 * active-index holes, inherited packed origins, SIMD tails and OpenMP tasks.
 */
#include "kernel/assembly/extract_panel.h"
#include "kernel/blas3/gemmt.h"
#include "kernel/blas3/gemmt_indexed.h"
#include "kernel/blas3/gemmt_rows.h"
#include "kernel/blas3/gemmt_tiled.h"
#include "kernel/blas3/syrk.h"
#include "kernel/lapack/ldlt_panel.h"
#include "kernel/blas3/syrk_direct.h"
#include "kernel/blas3/syrk_tiled.h"
#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

static void check(int dim, int rank, int origin, int layout, bool parallel_run) {
#ifndef _OPENMP
    (void)parallel_run;
#endif
    const int allocated = origin + dim + 7;
    std::vector<int> active;
    for (int i = 0; i < dim; ++i) {
        if ((layout == 1 && i%13 == 2) ||
            (layout == 2 && i%3 == 1) ||
            (layout == 3 && i%37 == 3)) { continue; }
        active.push_back(i);
    }
    std::vector<double> left(static_cast<std::size_t>(rank)*dim);
    std::vector<double> right(static_cast<std::size_t>(rank)*dim);
    for (int p = 0; p < rank; ++p) {
        for (int i = 0; i < dim; ++i) {
            const auto index = static_cast<std::size_t>(p)*dim+i;
            left[index] = std::sin(0.13*i+0.17*p)*0.3;
            right[index] = std::cos(0.07*i-0.11*p)*(p%2 == 0 ? 0.4 : -0.6);
        }
    }
    std::vector<double> expected(static_cast<std::size_t>(allocated)*(allocated+1)/2,1.25);
    for (int row : active) {
        const std::size_t physical = static_cast<std::size_t>(origin+row);
        const auto offset = physical*(physical+1)/2+origin;
        for (int col : active) {
            if (col > row) { break; }
            double v = expected[offset+col];
            for (int p = 0; p < rank; ++p) {
                const auto base = static_cast<std::size_t>(p)*dim;
                v -= left[base+row]*right[base+col];
            }
            expected[offset+col] = v;
        }
    }
    // Exercise every variant and the function that picks one, including the
    // threaded taskloop for sufficiently large matrix/rank combinations. All
    // inactive and guard positions must remain.
    const char* const names[]={"gemmt_rows","gemmt_tiled","gemmt_indexed","gemmt"};
    std::vector<double> scratch;
    for (int variant=0; variant<4; ++variant) {
        std::vector<double> actual(expected.size(),1.25);
        auto update = [&] {
            const mf::Panel<const double> l{left.data(),dim,rank,dim};
            const mf::Panel<const double> r{right.data(),dim,rank,dim};
            const mf::PackedLower<> c{actual.data(),origin};
            if (variant==0) { mf::kernel::gemmt_rows(l,r,active,c); }
            if (variant==1) { mf::kernel::gemmt_tiled(l,r,active,c); }
            if (variant==2) { mf::kernel::gemmt_indexed(l,r,active,c,scratch); }
            if (variant==3) { mf::kernel::gemmt(l,r,active,c,scratch); }
        };
#ifdef _OPENMP
        if (parallel_run) {
#pragma omp parallel num_threads(4)
#pragma omp single
            { update(); }
        } else
#endif
        { update(); }
        for (std::size_t i=0; i<expected.size(); ++i) {
            const double diff=std::abs(actual[i]-expected[i]);
            if (!std::isfinite(actual[i]) ||
                diff>2e-12*std::max(1.0,std::abs(expected[i]))) {
                throw std::runtime_error(
                    std::string(names[variant])+" differs from scalar reference at entry "+
                    std::to_string(i));
            }
        }
    }
}

static void check_normalized(int m,int k,int origin) {
    // Construct an exact signed factor with alternating positive/negative
    // pivots, then assemble its leading columns plus a nonzero trailing S.
    const int dim=m+origin+3;
    std::vector<double> packed(static_cast<std::size_t>(dim)*(dim+1)/2,7.0);
    std::vector<double> w(static_cast<std::size_t>(m)*k,0.0), signs(k);
    std::vector<double> storage(static_cast<std::size_t>(m)*k), inverse(k), d(k), found(k), scratch;
    std::vector<double*> cols(k);
    std::vector<const double*> suffix(k);
    for (int j=0;j<k;++j) {
        signs[j]=(j%2) ? -1.0 : 1.0;
        w[static_cast<std::size_t>(j)*m+j]=2.0+0.01*j;
        for (int r=j+1;r<m;++r) { w[static_cast<std::size_t>(j)*m+r]=0.1*std::sin(r+j*0.3); }
        cols[j]=storage.data()+static_cast<std::size_t>(j)*m;
    }
    auto at=[&](int r,int c)->double& {
        const auto row=static_cast<std::size_t>(origin+r);
        return packed[row*(row+1)/2+origin+c];
    };
    for (int r=0;r<m;++r) {
        for (int c=0;c<=r;++c) {
            double value=(c>=k) ? 0.25 : 0.0;
            for (int j=0;j<k;++j) {
                value+=signs[j]*w[static_cast<std::size_t>(j)*m+r]*w[static_cast<std::size_t>(j)*m+c];
            }
            at(r,c)=value;
        }
    }
    mf::kernel::extract_panel({packed.data(),origin},{cols.data(),m,k});
    if (!mf::kernel::ldlt_panel({cols.data(),m,k},inverse.data(),d.data(),found.data(),1e-12)) {
        throw std::runtime_error("Signed normalized panel rejected");
    }
    for (int j=0;j<k;++j) {
        if (found[j]!=signs[j]) { throw std::runtime_error("Signed normalized inertia mismatch"); }
        for (int r=j;r<m;++r) {
            if (std::abs(cols[j][r-j]-w[static_cast<std::size_t>(j)*m+r])>1e-11) {
                throw std::runtime_error("Signed normalized factor mismatch");
            }
        }
        suffix[j]=cols[j]+k-j;
    }
    const auto before=packed;
    const mf::ColumnPanel<const double> x{suffix.data(),m-k,k};
    const mf::PackedLower<> trailing{packed.data(),origin+k};
    for (int variant=0;variant<3;++variant) {
        packed=before;
        auto update=[&] {
            if (variant==0) { mf::kernel::syrk_direct(x,found.data(),trailing); }
            if (variant==1) { mf::kernel::syrk_tiled(x,found.data(),trailing,scratch); }
            if (variant==2) { mf::kernel::syrk(x,found.data(),trailing,scratch); }
        };
        update();
        for (int r=0;r<dim;++r) {
            for (int c=0;c<=r;++c) {
                const auto idx=static_cast<std::size_t>(r)*(r+1)/2+c;
                const double expected=(r<origin+m && c>=origin+k) ? 0.25 : before[idx];
                if (!std::isfinite(packed[idx]) || std::abs(packed[idx]-expected)>1e-11) {
                    throw std::runtime_error("Signed syrk or guard mismatch");
                }
            }
        }
        // Every entry of a small update must be checked, in all code paths
        const int size=m-k;
        for (int r=0;r<size;r+=(size<70 ? 1 : 97)) {
            for (int c : {0,r/2,r}) {
                packed=before;
                trailing(r,c)=std::numeric_limits<double>::infinity();
                bool rejected=false;
                try { update(); } catch (const std::runtime_error&) { rejected=true; }
                if (!rejected) { throw std::runtime_error("Signed syrk accepted a nonfinite entry"); }
            }
        }
    }
}

int main() {
    try {
        for (int m : {4,9,65,129,513}) {
            for (int k : {1,4,8,33,65,129}) {
                if (k<=m) { check_normalized(m,k,0); check_normalized(m,k,7); }
            }
        }
        // Exercise every remainder of the six-row tile and all four-lane
        // diagonal tails with signed factors and an inherited packed origin.
        for (int n=510;n<522;++n) { check_normalized(n+33,33,7); }
        check_normalized(1024+63,63,19);
        int cases = 0;
        for (int dim : {0,1,2,3,4,7,8,9,15,16,31,32,33,65,127,257}) {
            for (int rank : {1,2,8,32}) {
                for (int origin : {0,19}) {
                    for (int layout = 0; layout < 4; ++layout) {
                        check(dim,rank,origin,layout,false);
                        ++cases;
                    }
                }
            }
        }
        // Cross the intra-front parallel-work threshold with a contiguous
        // active set and a high enough rank, then exercise irregular holes.
        check(1025,64,19,0,true);
        check(1025,64,19,1,true);
        std::cout << "PASS: " << cases+2 << " gemmt cases\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "FAIL: " << e.what() << '\n';
        return 1;
    }
}
