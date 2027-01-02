/**
 * @file factor.cpp
 * @brief Passes the calls of Factor to the chosen method.
 */
#include "femf/factor.h"

#include <stdexcept>

namespace mf {

namespace {
void validate_options(const FactorOptions& o) {
    if (o.threads<1 || o.block_size<0 || o.block_size>256 ||
        o.supernode_size<0 || o.supernode_size>256 ||
        (o.type==Factorization::LDLT && o.block_size==1)) {
        throw std::runtime_error("Invalid factor options");
    }
}
} // namespace

void Factor::factorize_ldlt(const GeneralMatrix& matrix,const Symbolic& symbolic,const FactorOptions& options) {
    ldlt_.threads=options.threads;
    ldlt_.profile=options.profile;
    ldlt_.block_size=options.block_size ? options.block_size : 64;
    ldlt_.supernode_size=options.supernode_size ? options.supernode_size : 96;
    ldlt_.rank_tolerance=options.rank_tolerance;
    ldlt_.pivot_tolerance=options.pivot_tolerance;
    ldlt_.factorize(matrix,symbolic);
}

void Factor::factorize_lu(const GeneralMatrix& matrix,const Symbolic& symbolic,const FactorOptions& options) {
    lu_.threads=options.threads;
    lu_.profile=options.profile;
    lu_.rank_tolerance=options.rank_tolerance;
    lu_.pivot_tolerance=options.pivot_tolerance;
    lu_.factorize(matrix,symbolic);
}

void Factor::factorize(const Matrix& matrix,const Symbolic& symbolic,const FactorOptions& options) {
    if (options.type==Factorization::LDLT || options.type==Factorization::LU) {
        plan_=nullptr;
        validate_options(options);
        expanded_=GeneralMatrix::from_symmetric(matrix);
        factorize(expanded_,symbolic,options);
        return;
    }
    plan_=nullptr;
    mode_=Factorization::LLT;
    validate_options(options);
    if (options.type==Factorization::QR) { throw std::runtime_error("QR requires a QRSymbolic plan"); }
    threads=options.threads;
    profile=options.profile;
    update_block_size=options.block_size ? options.block_size : 128;
    supernode_size=options.supernode_size;
    CholeskyFactor::factorize(matrix,symbolic);
    plan_=&symbolic;
}

void Factor::factorize(const GeneralMatrix& matrix,const Symbolic& symbolic,const FactorOptions& options) {
    plan_=nullptr;
    mode_=options.type==Factorization::QR ? Factorization::LLT : options.type;
    validate_options(options);
    if (options.type==Factorization::QR) { throw std::runtime_error("QR requires a QRSymbolic plan"); }
    if (options.type==Factorization::LLT) {
        throw std::runtime_error("LLT expects a symmetric lower CSC Matrix");
    }
    // Release the factors of the method that is not used
    if (options.type==Factorization::LU) {
        ldlt_=LDLTFactor{};
        factorize_lu(matrix,symbolic,options);
    } else {
        lu_=LUFactor{};
        factorize_ldlt(matrix,symbolic,options);
    }
    plan_=&symbolic;
}

std::vector<double> Factor::solve(const std::vector<double>& rhs) const {
    if (mode_==Factorization::QR) return qr_.solve(rhs);
    if (!plan_) { throw std::runtime_error("Factor is not ready"); }
    if (mode_==Factorization::LLT) { return CholeskyFactor::solve(*plan_,rhs); }
    return mode_==Factorization::LU ? lu_.solve(rhs) : ldlt_.solve(rhs);
}

void Factor::solve(std::span<const double> rhs,std::span<double> result,SolveWorkspace& workspace) const {
    if (mode_==Factorization::QR) { qr_.solve(rhs,result,workspace); return; }
    if (!plan_) { throw std::runtime_error("Factor is not ready"); }
    if (mode_==Factorization::LLT) { CholeskyFactor::solve(*plan_,rhs,result,workspace); }
    else if (mode_==Factorization::LU) { lu_.solve(rhs,result,workspace); }
    else { ldlt_.solve(rhs,result,workspace); }
}

void Factor::reserve(SolveWorkspace& workspace) const {
    if (mode_==Factorization::QR) { qr_.reserve(workspace); return; }
    if (!plan_) { throw std::runtime_error("Factor is not ready"); }
    const auto n=plan_->parent.size();
    if (mode_==Factorization::LLT) {
        workspace.panel_width.reserve(n);
    } else {
        workspace.y.reserve(n);
        workspace.product.reserve(n);
    }
    const auto tasks=statistics().solve_tasks;
    if (workspace.contributions.size()<tasks) { workspace.contributions.resize(tasks); }
    for (auto& buffer:workspace.contributions) { buffer.reserve(n); }
    workspace.errors.reserve(tasks);
}

void Factor::factorize(const GeneralMatrix& matrix,const QRSymbolic& symbolic,const QROptions& options) {
    plan_=nullptr;mode_=Factorization::QR;qr_.factorize(matrix,symbolic,options);
}
const QRFactor& Factor::qr() const {
    if(mode_!=Factorization::QR || !qr_.ready()) throw std::runtime_error("QR factor is not ready");
    return qr_;
}
QRFactor& Factor::qr() {
    if(mode_!=Factorization::QR || !qr_.ready()) throw std::runtime_error("QR factor is not ready");
    return qr_;
}
FactorStatistics Factor::statistics() const {
    if(mode_==Factorization::QR) {
        const auto& q=qr();FactorStatistics s;s.rank=q.rank();s.estimated_rank=q.estimated_rank();s.minimum_pivot=q.minimum_pivot();
        s.fronts=q.fronts();s.maximum_front=q.maximum_front();
        return s;
    }
    if (!plan_) { throw std::runtime_error("Factor is not ready"); }
    FactorStatistics s;
    if (mode_==Factorization::LLT) {
        s.rank=s.positive_directions=static_cast<int>(plan_->parent.size());
        s.maximum_front=plan_->max_front;
        s.fronts=assembled_fronts;
        s.minimum_pivot=minimum_pivot;
        s.solve_tasks=solve_tasks();
    } else if (mode_==Factorization::LU) {
        s.rank=lu_.rank;
        s.delayed_candidates=lu_.delayed_candidates;
        s.maximum_front=lu_.maximum_front;
        s.minimum_pivot=lu_.minimum_pivot;
    } else {
        s.rank=ldlt_.rank;
        s.positive_directions=ldlt_.positive_directions;
        s.negative_directions=ldlt_.negative_directions;
        s.two_by_two_pivots=ldlt_.two_by_two_pivots;
        s.delayed_candidates=ldlt_.delayed_candidates;
        s.maximum_front=ldlt_.maximum_front;
        s.fronts=ldlt_.grouped_fronts;
        s.minimum_pivot=ldlt_.minimum_pivot;
        s.normalized_panel_pivots=ldlt_.normalized_panel_pivots;
        s.blocked_panels=ldlt_.blocked_panels;
        s.relaxed_groups=ldlt_.relaxed_groups;
        s.fast_path_pivots=ldlt_.fast_path_pivots;
        s.fallback_searches=ldlt_.fallback_searches;
        s.solve_tasks=ldlt_.solve_plan.subtrees.size();
    }
    return s;
}

} // namespace mf
