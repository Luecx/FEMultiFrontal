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
    // Q is m x m; R is m x n in column_order(), which can differ
    // from the symbolic ordering under numerical pivoting. All computed
    // directions (including the numerical-null residual block) are retained.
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
    int factorization_rank() const {return options_.rank_revealing?static_cast<int>(numeric_rows_.size()):rank();}
    const std::vector<int>& column_order() const;
    std::size_t delayed_pivots() const {return delayed_pivots_;}
    double absolute_rank_tolerance() const {return absolute_rank_tolerance_;}
    std::size_t numeric_max_rows() const {return numeric_max_rows_;}
    std::size_t numeric_max_columns() const {return numeric_max_columns_;}
    std::size_t reflector_entries() const;
    std::size_t r_entries() const;
    std::size_t peak_workspace_bytes() const {return peak_workspace_bytes_;}
    std::size_t inherited_fronts() const {return inherited_fronts_;}
    int threads_used() const {return threads_used_;}
    std::size_t fronts() const {return records_.size();}
    std::size_t maximum_front() const {return ready_?numeric_max_columns_:0;}
    double minimum_pivot() const {return minimum_pivot_;}
    bool ready() const {return ready_;}
    // Sum of front-local elapsed times; concurrent phases may overlap.
    const std::array<double,PhaseCount>& profile_seconds() const {return profile_seconds_;}
private:
    struct Reflector {int first,end;std::size_t offset;double tau;};
    struct Record {
        std::vector<int> slots;
        std::vector<Reflector> reflectors;
        memory::UninitializedValues tails;
    };
    struct NumericRow {
        int pivot,slot; // symbolic column and original row slot
        std::vector<int> columns;
        memory::Values values;
    };
    std::vector<NumericRow> numeric_rows_;
    std::vector<int> numeric_order_,numeric_inverse_;
    std::size_t delayed_pivots_=0,numeric_max_rows_=0,numeric_max_columns_=0;
    double absolute_rank_tolerance_=0.;
    void factorize_rank_revealing(const GeneralMatrix&,const QRSymbolic&,const QROptions&);
    const QRSymbolic* symbolic_=nullptr; // same lifetime contract as existing Factor
    QROptions options_;
    memory::UninitializedValues r_values_;
    std::vector<Record> records_;
    std::vector<int> pivot_slot_,pivot_columns_,output_slots_;
    int estimated_rank_=0,threads_used_=1;
    double minimum_pivot_=0;
    std::size_t peak_workspace_bytes_=0,inherited_fronts_=0;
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
