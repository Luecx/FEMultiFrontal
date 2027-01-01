/**
 * @file factor.h
 * @brief One factor for LLT, LDLT, LU and QR.
 */
#pragma once

#include "femf/cholesky_factor.h"
#include "femf/factor_options.h"
#include "femf/general_matrix.h"
#include "femf/ldlt_factor.h"
#include "femf/lu_factor.h"
#include "femf/profile.h"
#include "femf/qr_factor.h"
#include "femf/solve_workspace.h"
#include "femf/symbolic.h"

#include <span>
#include <vector>

namespace mf {

// Unified public factor interface. The old specialized types remain
// available internally for benchmark diagnostics and existing clients.
class Factor : public CholeskyFactor {
public:
    Factor()=default;
    Factor(const Factor&)=delete;
    Factor& operator=(const Factor&)=delete;
    Factor(Factor&&)=delete;
    Factor& operator=(Factor&&)=delete;

    void factorize(const Matrix& matrix,const Symbolic& symbolic) {
        plan_=nullptr;
        mode_=Factorization::LLT;
        CholeskyFactor::factorize(matrix,symbolic);
        mode_=Factorization::LLT;
        plan_=&symbolic;
    }
    using CholeskyFactor::solve;

    // Input and symbolic plan must outlive solve. Symmetric lower CSC is
    // expanded only for pivoted modes; the wrapper owns that expansion.
    void factorize(const Matrix& matrix,const Symbolic& symbolic,const FactorOptions& options);
    void factorize(const GeneralMatrix& matrix,const Symbolic& symbolic,const FactorOptions& options);
    std::vector<double> solve(const std::vector<double>& rhs) const;
    // The same without allocations if the workspace was reserved for this factor.
    // QR with several threads still allocates in its scheduler. rhs has one entry
    // per row, result one per column, and they must not overlap.
    void solve(std::span<const double> rhs,std::span<double> result,SolveWorkspace& workspace) const;
    void reserve(SolveWorkspace& workspace) const;
    FactorStatistics statistics() const;
    // QR accepts arbitrary rectangular CSC. The QRSymbolic plan must outlive
    // this factor; permutations are internal and solves use original coordinates.
    void factorize(const GeneralMatrix&,const QRSymbolic&,const QROptions& options={});
    const QRFactor& qr() const;
    QRFactor& qr();

private:
    void factorize_ldlt(const GeneralMatrix& matrix,const Symbolic& symbolic,const FactorOptions& options);
    void factorize_lu(const GeneralMatrix& matrix,const Symbolic& symbolic,const FactorOptions& options);

    // LDLT and LU retain a pointer to their input, so copying/moving
    // the wrapper would invalidate pointers into owned conversion storage.
    Factorization mode_=Factorization::LLT;
    const Symbolic* plan_=nullptr;
    GeneralMatrix expanded_;
    LDLTFactor ldlt_;
    LUFactor lu_;
    QRFactor qr_;
};

} // namespace mf
