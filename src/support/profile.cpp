#include "femf/profile.h"

#include "support/openmp.h"

namespace mf {

void Profile::prepare(int threads) {
    if (slots_.size() < static_cast<std::size_t>(threads)) { slots_.resize(threads); }
}

// The caller may itself run inside a parallel region of another program part
Profile::Slot& Profile::own_slot() { return slots_[omp_get_thread_num() % slots_.size()]; }

void Profile::add(Phase phase, double seconds) {
    own_slot().seconds[static_cast<std::size_t>(phase)] += seconds;
}

void Profile::add(Counter counter, std::size_t count) {
    own_slot().counts[static_cast<std::size_t>(counter)] += count;
}

double Profile::seconds(Phase phase) const {
    double sum = 0.0;
    for (const Slot& slot : slots_) { sum += slot.seconds[static_cast<std::size_t>(phase)]; }
    return sum;
}

std::size_t Profile::count(Counter counter) const {
    std::size_t sum = 0;
    for (const Slot& slot : slots_) { sum += slot.counts[static_cast<std::size_t>(counter)]; }
    return sum;
}

const char* Profile::name(Phase phase) {
    switch (phase) {
        case Phase::Read:             return "read";
        case Phase::Order:            return "order";
        case Phase::Permute:          return "permute";
        case Phase::Analyze:          return "analyze";
        case Phase::Factor:           return "factor";
        case Phase::Solve:            return "solve";
        case Phase::Adjacency:        return "adjacency";
        case Phase::PatternHash:      return "pattern_hash";
        case Phase::CandidateSort:    return "candidate_sort";
        case Phase::ExactCompression: return "exact_compression";
        case Phase::NearCompression:  return "near_compression";
        case Phase::CompressedGraph:  return "compressed_graph";
        case Phase::EdgeWeights:      return "edge_weights";
        case Phase::Dissection:       return "dissection";
        case Phase::Expansion:        return "expansion";
        case Phase::Coarsen:          return "coarsen";
        case Phase::InitialSeparator: return "initial_separator";
        case Phase::InitialRefine:    return "initial_refine";
        case Phase::Refine:           return "refine";
        case Phase::Split:            return "split";
        case Phase::Leaf:             return "leaf";
        case Phase::FrontRows:        return "front_rows";
        case Phase::FrontZero:        return "front_zero";
        case Phase::FrontMap:         return "front_map";
        case Phase::OriginalEntries:  return "original_entries";
        case Phase::ExtendAdd:        return "extend_add";
        case Phase::Memory:           return "memory";
        case Phase::CacheSetup:       return "cache_setup";
        case Phase::CacheRefresh:     return "cache_refresh";
        case Phase::CacheApply:       return "cache_apply";
        case Phase::PivotSearch:      return "pivot_search";
        case Phase::Panel:            return "panel";
        case Phase::PivotRecords:     return "pivot_records";
        case Phase::LeadingBlock:     return "leading_block";
        case Phase::TriangularSolve:  return "triangular_solve";
        case Phase::Schur:            return "schur";
        case Phase::Compression:      return "compression";
        case Phase::Contribution:     return "contribution";
        case Phase::Export:           return "export";
        case Phase::FactorPack:       return "factor_pack";
        case Phase::Other:            return "other";
        case Phase::Count:            break;
    }
    return "";
}

const char* Profile::name(Counter counter) {
    switch (counter) {
        case Counter::RowListsContained:         return "row_lists_contained";
        case Counter::RowListsMerged:            return "row_lists_merged";
        case Counter::ExtendAddRunSources:       return "extend_add_run_sources";
        case Counter::ExtendAddRunRows:          return "extend_add_run_rows";
        case Counter::CacheRows:                 return "cache_rows";
        case Counter::BatchAttempts:             return "batch_attempts";
        case Counter::BatchAccepted:             return "batch_accepted";
        case Counter::ContributionsMoved:        return "contributions_moved";
        case Counter::ContributionEntriesCopied: return "contribution_entries_copied";
        case Counter::Count:                     break;
    }
    return "";
}

} // namespace mf
