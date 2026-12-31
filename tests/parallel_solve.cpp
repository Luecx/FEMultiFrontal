// Exercise the shared solve engine with large enough factors to activate it.
// Four dense branches provide >100k stored coefficients without a large test.
#include "femf/factor.h"
#include "femf/general_matrix.h"
#include "femf/symbolic.h"

#include <omp.h>
#include <algorithm>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
constexpr int branches=4, width=256;

enum class Case { DisconnectedSPD, ConnectedSPD, Delayed, Singular };

mf::Matrix make_matrix(Case kind) {
    const bool connected=kind!=Case::DisconnectedSPD;
    const int root=branches*width;
    mf::Matrix a;
    a.n=root+int(connected);
    a.ptr.push_back(0);
    for (int c=0;c<a.n;++c) {
        if (c==root) {
            // Both saddle partners need weak diagonals: otherwise the
            // separator can take a stable 1x1 pivot and avoid a 2x2 block.
            if (kind!=Case::Delayed) {
                a.row.push_back(c);
                a.value.push_back(kind==Case::Singular ? double(root)/width : 4.0);
            }
        } else {
            const bool delayed=kind==Case::Delayed && c==width-1;
            if (!delayed) {
                a.row.push_back(c);
                a.value.push_back(kind==Case::Singular ? 1.0 : 4.0);
            }
            const int end=(c/width+1)*width;
            for (int r=c+1;r<end;++r) {
                a.row.push_back(r);
                a.value.push_back(kind==Case::Singular ? -1.0/width : -0.0001);
            }
            if (connected) {
                a.row.push_back(root);
                a.value.push_back(kind==Case::Singular ? -1.0/width : delayed ? 1.0 : -0.001);
            }
        }
        a.ptr.push_back(a.row.size());
    }
    return a;
}

void require(bool ok,const char* message) {
    if (!ok) { throw std::runtime_error(message); }
}

double relative(const std::vector<double>& a,const std::vector<double>& b) {
    long double e=0.0L,norm=0.0L;
    for (std::size_t i=0;i<a.size();++i) {
        const long double d=static_cast<long double>(a[i])-b[i];
        e+=d*d;
        norm+=static_cast<long double>(b[i])*b[i];
    }
    return std::sqrt(e/std::max(norm,1e-30L));
}

void test_case(Case kind,int threads) {
    const auto a=make_matrix(kind);
    const auto full=mf::GeneralMatrix::from_symmetric(a);
    const auto symbolic=mf::Symbolic::analyze(a,threads);

    mf::PivotFactor ldlt;
    ldlt.threads=threads;
    ldlt.block_size=32;
    ldlt.supernode_size=32;
    ldlt.factorize(full,symbolic);
    const bool singular=kind==Case::Singular;
    const bool spd=kind==Case::ConnectedSPD || kind==Case::DisconnectedSPD;
    require(ldlt.rank==a.n-int(singular),"Unexpected rank");
    if (kind==Case::Delayed) {
        require(ldlt.delayed_candidates>0,"Expected a delayed pivot across the cut");
        require(ldlt.two_by_two_pivots>0,"Expected a 2x2 pivot");
    }
    if (threads>1) {
        require(ldlt.solve_plan.parallel(),"LDLT parallel plan not activated");
    }
    mf::CholeskyFactor llt;
    if (spd) {
        llt.threads=threads;
        llt.factorize(a,symbolic);
        if (threads>1) { require(llt.solve_tasks()>1,"LLT parallel plan not activated"); }
    }

    // Reuse the numerical factors and plan for several different loads.
    for (int k=0;k<3;++k) {
        std::vector<double> exact(a.n);
        for (int i=0;i<a.n;++i) {
            exact[i]=std::sin((i+1)*(0.071+0.013*k))+0.2*std::cos(i*0.031);
        }
        const auto rhs=full.multiply(exact);
        const auto x=ldlt.solve(rhs);
        ldlt.threads=1;
        const auto reference=ldlt.solve(rhs);
        ldlt.threads=threads;
        require(relative(full.multiply(x),rhs)<1e-8,"LDLT residual");
        require(relative(x,reference)<1e-8,"LDLT serial/parallel disagreement");
        if (!singular) { require(relative(x,exact)<1e-8,"LDLT forward error"); }
        if (spd) {
            const auto y=llt.solve(symbolic,rhs);
            llt.threads=1;
            const auto serial=llt.solve(symbolic,rhs);
            llt.threads=threads;
            require(relative(full.multiply(y),rhs)<1e-8,"LLT residual");
            require(relative(y,serial)<1e-8,"LLT serial/parallel disagreement");
        }
    }

    if (singular) {
        bool rejected=false;
        try { (void)ldlt.solve(std::vector<double>(a.n,1.0)); }
        catch (const std::runtime_error&) { rejected=true; }
        require(rejected,"Incompatible singular RHS accepted");
    }
    std::cout << "case=" << int(kind) << " threads=" << threads
              << " ldlt_tasks=" << ldlt.solve_plan.subtrees.size()
              << " llt_tasks=" << llt.solve_tasks()
              << " rank=" << ldlt.rank
              << " delays=" << ldlt.delayed_candidates
              << " pivots2=" << ldlt.two_by_two_pivots << " PASS\n";
}

// Four dense unsymmetric branches with one separator, large enough for a task
// per branch. The factors must not depend on the number of threads.
mf::GeneralMatrix make_unsymmetric() {
    constexpr int size=420, root=branches*size;
    mf::GeneralMatrix a;
    a.n=root+1;
    a.ptr.push_back(0);
    for (int c=0;c<a.n;++c) {
        const int begin=c/size*size;
        for (int r=c==root ? 0 : begin;r<(c==root ? root : begin+size);++r) {
            a.row.push_back(r);
            a.value.push_back(std::sin(0.7*r+1.3*c)+(r==c ? 30.0 : 0.0));
        }
        a.row.push_back(root);
        a.value.push_back(c==root ? 50.0 : 0.01*std::cos(c));
        a.ptr.push_back(a.row.size());
    }
    return a;
}

void test_unsymmetric(const std::vector<int>& counts) {
    auto a=make_unsymmetric();
    const auto symbolic=mf::Symbolic::analyze(a.ordering_graph());
    int large=0;
    for (std::size_t i=0;i+1<symbolic.parent.size();++i) {
        const int parent=symbolic.parent[i];
        large+=parent==a.n-1 && symbolic.subtree_work[i]>2e7 && symbolic.subtree_size[i]>256;
    }
    require(large==branches,"LU branches are too small for tasks");

    std::vector<double> exact(a.n), first;
    for (int i=0;i<a.n;++i) { exact[i]=std::sin(0.071*(i+1)); }
    const auto rhs=a.multiply(exact);
    for (int threads:counts) {
        mf::PivotFactor lu;
        lu.kind=mf::PivotFactor::Kind::General;
        lu.threads=threads;
        lu.factorize(a,symbolic);
        const auto x=lu.solve(rhs);
        require(lu.rank==a.n && relative(x,exact)<1e-8,"LU forward error");
        if (first.empty()) { first=x; }
        require(x==first,"LU depends on the number of threads");
    }

    // An error inside a task has to reach the caller
    a.value[a.ptr[1]]=std::nan("");
    for (int threads:counts) {
        mf::PivotFactor lu;
        lu.kind=mf::PivotFactor::Kind::General;
        lu.threads=threads;
        bool rejected=false;
        try { lu.factorize(a,symbolic); }
        catch (const std::runtime_error&) { rejected=true; }
        require(rejected && !lu.ready,"LU accepted a nonfinite matrix");
    }
    std::cout << "PASS: unsymmetric LU with " << counts.size() << " thread counts\n";
}
} // namespace

int main() {
    try {
        std::vector<int> counts{1};
        if (omp_get_thread_limit()>=2) { counts.push_back(2); }
        if (omp_get_thread_limit()>=4) { counts.push_back(4); }
        for (int threads:counts) {
            for (Case kind:{Case::DisconnectedSPD,Case::ConnectedSPD,
                            Case::Delayed,Case::Singular}) {
                test_case(kind,threads);
            }
        }
        test_unsymmetric(counts);
    } catch (const std::exception& e) {
        std::cerr << "FAIL parallel solve: " << e.what() << '\n';
        return 1;
    }
    return 0;
}
