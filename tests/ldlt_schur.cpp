/**
 * @file ldlt_schur.cpp
 * @brief Regression tests for signed tiled LDLT Schur updates.
 *
 * Covers both signs of D, negative/positive corrections, 2x2 rank columns,
 * active-index holes, inherited packed origins, SIMD tails and OpenMP tasks.
 */
#include "ldlt_schur.h"
#include "ldlt_indexed_schur.h"
#include "ldlt_tiled_front.h"
#include "memory.h"
#include <algorithm>
#include <cmath>
#include <iostream>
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
    // Exercise both the incumbent and the new index-aware packed panel
    // implementation, including the threaded taskloop for sufficiently large
    // matrix/rank combinations. All inactive and guard positions must remain.
    for (int variant=0; variant<5; ++variant) {
        std::vector<double> actual(expected.size(),1.25);
        const int tile=variant>=2 ? 16<<(variant-2) : 0;
        mf::memory::Values tiled(tile ? mf::dense::front_storage_entries(allocated,tile) : 0,1.25);
        if (tile && reinterpret_cast<std::uintptr_t>(tiled.data())%64) {
            throw std::runtime_error("Unaligned frontal tiles");
        }
        auto update = [&] {
            if (variant==0) {
                mf::dense::rank_k_ldlt_tiled(
                    origin,dim,active,rank,left.data(),right.data(),actual.data());
            } else if (variant==1) {
                mf::dense::rank_k_ldlt_indexed_packed(
                    origin,dim,active,rank,left.data(),right.data(),actual.data());
            } else {
                mf::dense::rank_k_ldlt_tile_storage(tile,origin,dim,active,rank,left.data(),right.data(),tiled.data());
            }
        };
#ifdef _OPENMP
        if (parallel_run) {
#pragma omp parallel num_threads(4)
#pragma omp single
            { update(); }
        } else
#endif
        { update(); }
        if (tile) {
            // Recover only the lower physical triangle. Also verify the
            // unused diagonal upper triangle and edge padding stayed intact.
            const int nt=(allocated+tile-1)/tile;
            for (int tr=0;tr<nt;++tr) for (int tc=0;tc<=tr;++tc) {
                const auto base=mf::dense::front_lower_offset(tr*tile,tc*tile,tile);
                for (int r=0;r<tile;++r) for (int c=0;c<tile;++c) {
                    const int pr=tr*tile+r, pc=tc*tile+c;
                    const double v=tiled[base+r*tile+c];
                    if (pr>=allocated || pc>=allocated || pc>pr) {
                        if (v!=1.25) { throw std::runtime_error("Tiled guard entry modified"); }
                    } else {
                        actual[mf::dense::front_lower_offset(pr,pc,0)]=v;
                    }
                }
            }
        }
        for (std::size_t i=0; i<expected.size(); ++i) {
            const double diff=std::abs(actual[i]-expected[i]);
            if (!std::isfinite(actual[i]) ||
                diff>2e-12*std::max(1.0,std::abs(expected[i]))) {
                throw std::runtime_error(
                    std::string(variant==0?"Tiled kernel":variant==1?"Indexed packed":"Tile storage")+
                    " LDLT Schur update differs from scalar reference at entry "+
                    std::to_string(i));
            }
        }
    }
}

int main() {
    try {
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
        // Explicit nonfinite rejection on SIMD and scalar paths. Both active
        // layouts include a lower off-diagonal tile; the overflow is deliberate.
        for (int tile : {16,32,64}) {
            const int dim=2*tile;
            std::vector<int> active(dim);
            for (int i=0;i<dim;++i) { active[i]=i; }
            std::vector<double> l(dim,1e308), r(dim,1e308);
            mf::memory::Values front(mf::dense::front_storage_entries(dim,tile),0.0);
            bool rejected=false;
            try {
                mf::dense::rank_k_ldlt_tile_storage(tile,0,dim,active,1,l.data(),r.data(),front.data());
            } catch (const std::runtime_error&) { rejected=true; }
            if (!rejected) { throw std::runtime_error("Tile storage accepted nonfinite Schur update"); }
        }
        // Cross the intra-front parallel-work threshold with a contiguous
        // active set and a high enough rank, then exercise irregular holes.
        check(1025,64,19,0,true);
        check(1025,64,19,1,true);
        std::cout << "PASS: " << cases+2 << " packed and tile-storage LDLT Schur cases\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "FAIL: " << e.what() << '\n';
        return 1;
    }
}
