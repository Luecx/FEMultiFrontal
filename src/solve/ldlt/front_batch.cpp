#include "kernel/assembly/extract_panel.h"
#include "kernel/blas1/contains_zero.h"
#include "kernel/blas3/gemmt.h"
#include "kernel/blas3/syrk.h"
#include "kernel/lapack/ldlt_panel.h"
#include "math/panel.h"
#include "solve/ldlt/front_elimination.h"

#include <algorithm>
#include <cmath>

namespace mf::ldlt {

bool FrontElimination::eliminate_batch(int columns) {
    const int rows = static_cast<int>(active_.size());
    if (profile_) { profile_->add(Counter::BatchAttempts); }
    scratch_.batch.resize(static_cast<std::size_t>(rows)*columns);
    scratch_.batch_columns.resize(columns);
    scratch_.batch_inverse.resize(columns);
    scratch_.batch_d.resize(columns);
    scratch_.batch_signs.resize(columns);
    for (int j=0; j<columns; ++j) {
        scratch_.batch_columns[j]=scratch_.batch.data()+static_cast<std::size_t>(j)*rows;
    }
    const ColumnPanel<double> batch{scratch_.batch_columns.data(),rows,columns};
    const PackedLower lower = front_.lower();
    if (active_.back()-active_.front()+1==rows) {
        kernel::extract_panel({front_.values.data(),front_.origin+active_.front()},batch);
    } else {
        for (int r=0;r<rows;++r) {
            for (int j=0;j<columns && j<=r;++j) {
                scratch_.batch_columns[j][r-j]=lower(active_[r],active_[j]);
            }
        }
    }
    const bool valid = kernel::ldlt_panel(batch, scratch_.batch_inverse.data(), scratch_.batch_d.data(),
                                          scratch_.batch_signs.data(), factor_.rank_tolerance);
    const int stable = valid ? count_stable(columns) : 0;
    if (stable == 0) {
        watch_.lap(Phase::Panel);
        return false;
    }
    if (profile_) { profile_->add(Counter::BatchAccepted); }
    record_batch(stable);
    update_batch(stable);
    return true;
}

int FrontElimination::count_stable(int columns) const {
    const int rows = static_cast<int>(active_.size());
    // Each completed column represents the exact signed
    // scalar pivot before any subsequent elimination.
    // Commit the stable prefix even if a later threshold
    // fails; the unused trial columns have no side effects.
    int accepted=0;
    for (int j=0;j<columns;++j) {
        const double* const column=scratch_.batch_columns[j];
        const double root=column[0];
        const double d=std::abs(scratch_.batch_d[j]);
        double maximum=d;
        bool stable=std::isfinite(d) && d>factor_.rank_tolerance;
        for (int r=j+1;r<rows && stable;++r) {
            const double c=column[r-j];
            const double coupling=c*root;
            stable=std::isfinite(coupling) && std::isfinite(c);
            maximum=std::max(maximum,std::abs(coupling));
        }
        if (!stable || d<factor_.pivot_tolerance*maximum) { break; }
        ++accepted;
    }
    return accepted;
}

void FrontElimination::record_batch(int columns) {
    const int rows = static_cast<int>(active_.size());
    record_.normalized_pivots += columns;
    int first_shared=-1;
    std::size_t shared_begin=0;
    for (int j=0; j<columns; ++j) {
        LDLTPivot block;
        block.rows[0]=front_.rows[active_[j]];
        block.d=PivotBlock::scalar(scratch_.batch_d[j]);
        block.normalized=true;
        block.lower_begin=lower_rows_.size();
        block.value_begin=lower_values_.size();
        // Most columns are dense and can be appended at once
        const double* begin=scratch_.batch_columns[j]+1;
        const double* end=begin+(rows-j-1);
        if (!kernel::contains_zero(begin,end)) {
            lower_values_.insert(lower_values_.end(),begin,end);
        } else {
            for (int r=j+1; r<rows; ++r) {
                const double l=scratch_.batch_columns[j][r-j];
                if (l!=0.0) {
                    lower_values_.push_back(l);
                }
            }
        }
        block.lower_count=lower_values_.size()-block.value_begin;
        if (block.lower_count==static_cast<std::size_t>(rows-j-1)) {
            if (first_shared==-1) {
                first_shared=j+1;
                shared_begin=lower_rows_.size();
                for (int r=j+1;r<rows;++r) { lower_rows_.push_back(front_.rows[active_[r]]); }
            }
            block.lower_begin=shared_begin+static_cast<std::size_t>(j+1-first_shared);
        } else {
            for (int r=j+1;r<rows;++r) {
                if (scratch_.batch_columns[j][r-j]!=0.0) {
                    lower_rows_.push_back(front_.rows[active_[r]]);
                }
            }
        }
        record_.pivots.push_back(block);
        ++record_.fast_pivots;
    }
}

// Subtract the pivots from the remaining rows of the front
void FrontElimination::update_batch(int columns) {
    const int rows = static_cast<int>(active_.size());
    // C21 is already normalized: no L/R materialization.
    scratch_.columns.resize(columns);
    for (int j=0;j<columns;++j) { scratch_.columns[j]=scratch_.batch_columns[j]+columns-j; }
    const int count=rows-columns;
    active_.erase(active_.begin(),active_.begin()+columns);
    watch_.lap(Phase::Panel);
    if (count>0) {
        if (active_.back()-active_.front()+1==count) {
            kernel::syrk({scratch_.columns.data(),count,columns},scratch_.batch_signs.data(),
                         {front_.values.data(),front_.origin+active_.front()},scratch_.schur);
        } else {
            // Delayed pivots leave holes in physical packed
            // storage. Reuse the LDLT update with
            // W and J*W rather than constructing unit L/R.
            scratch_.scaled_panel.resize(static_cast<std::size_t>(width_)*columns);
            scratch_.signed_panel.resize(static_cast<std::size_t>(width_)*columns);
            for (int j=0;j<columns;++j) {
                const auto base=static_cast<std::size_t>(j)*width_;
                for (int r=0;r<count;++r) {
                    const double w=scratch_.columns[j][r];
                    scratch_.scaled_panel[base+active_[r]]=w;
                    scratch_.signed_panel[base+active_[r]]=scratch_.batch_signs[j]*w;
                }
            }
            kernel::gemmt({scratch_.scaled_panel.data(),width_,columns,width_},{scratch_.signed_panel.data(),width_,columns,width_},
                          active_,{front_.values.data(),front_.origin},scratch_.schur);
        }
    }
    watch_.lap(Phase::Schur);
    ++record_.panels;
    current_.clear_rows();
    current_.load_diagonal(active_);
    watch_.lap(Phase::CacheRefresh);
}

} // namespace mf::ldlt
