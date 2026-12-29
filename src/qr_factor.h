#pragma once
#include "qr_symbolic.h"
#include <memory>
#include <array>
#include <vector>

namespace mf {

class QRFactor {
public:
    enum Phase { Assembly, PivotPanel, Compression, Export, PhaseCount };
    QRFactor()=default;
    QRFactor(const QRFactor&)=delete;
    QRFactor& operator=(const QRFactor&)=delete;
    void factorize(const GeneralMatrix&,const QRSymbolic&,const QROptions& options={});
    // Q is m x m; R is m x n in ordered columns. Economy R keeps accepted
    // pivot rows only. R and Q include contribution-compression transforms.
    std::vector<double> apply_QT(const std::vector<double>& x,int nrhs=1) const;
    std::vector<double> apply_Q(const std::vector<double>& x,int nrhs=1) const;
    GeneralMatrix R() const;
    // Basic least-squares solution, free ordered coordinates zero.
    std::vector<double> solve(const std::vector<double>& b) const;
    // Actual minimum-norm LS solution for the retained computed rank.
    // Preparation reuses a second sparse QR of R_active^T for multiple RHS.
    void prepare_minimum_norm();
    std::vector<double> solve_minimum_norm(const std::vector<double>& b) const;
    int rank() const { return static_cast<int>(pivot_columns_.size()); }
    int estimated_rank() const { return estimated_rank_; }
    std::size_t reflector_entries() const;
    std::size_t r_entries() const;
    std::size_t peak_workspace_bytes() const {return peak_workspace_bytes_;}
    std::size_t inherited_fronts() const {return inherited_fronts_;}
    std::size_t tpqrt_fronts() const {return tpqrt_fronts_;}
    std::size_t tpqrt_fallbacks() const {return tpqrt_fallbacks_;}
    int threads_used() const {return threads_used_;}
    std::size_t fronts() const {return records_.size();}
    std::size_t maximum_front() const {return ready_?symbolic_->max_columns:0;}
    double minimum_pivot() const {return minimum_pivot_;}
    bool ready() const {return ready_;}
    // Sum of front-local elapsed times; concurrent phases may overlap.
    const std::array<double,PhaseCount>& profile_seconds() const {return profile_seconds_;}
private:
    struct Reflector {int first,end;std::size_t offset;double tau;int tail_first;int tail_begin()const{return tail_first;}};
    struct Record {
        std::vector<int> slots;
        std::vector<Reflector> reflectors;
        memory::UninitializedValues tails;
    };
    const QRSymbolic* symbolic_=nullptr; // same lifetime contract as existing Factor
    QROptions options_;
    memory::UninitializedValues r_values_;
    std::vector<Record> records_;
    std::vector<int> pivot_slot_,pivot_columns_,output_slots_;
    int estimated_rank_=0,threads_used_=1;
    double minimum_pivot_=0;
    std::size_t peak_workspace_bytes_=0,inherited_fronts_=0,tpqrt_fronts_=0,tpqrt_fallbacks_=0;
    bool ready_=false;
    std::array<double,PhaseCount> profile_seconds_{};
    std::unique_ptr<QRSymbolic> minimum_plan_;
    std::unique_ptr<QRFactor> minimum_factor_;
    void require_ready() const;
    const double* r_row(int col) const;
    std::vector<double> apply(const std::vector<double>&,int,bool) const;
    void apply_front(const Record&,double*,int,bool) const;
    std::vector<double> solve_transposed_full_column_rank(const std::vector<double>&) const;
};
} // namespace mf
