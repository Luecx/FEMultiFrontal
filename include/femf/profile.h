#pragma once

#include <array>
#include <chrono>
#include <cstddef>
#include <vector>

namespace mf {

// Everything that is measured. A method uses the entries that apply to it.
enum class Phase {
    // Steps of a run
    Read, Order, Permute, Analyze, Factor, Solve,
    // Ordering
    Adjacency, PatternHash, CandidateSort, ExactCompression, NearCompression, CompressedGraph,
    EdgeWeights, Dissection, Expansion,
    // Inside the dissection. InitialSeparator and Refine include InitialRefine.
    Coarsen, InitialSeparator, InitialRefine, Refine, Split, Leaf,
    // Assembly of a front
    FrontRows, FrontZero, FrontMap, OriginalEntries, ExtendAdd, Memory,
    // Elimination in a front
    CacheSetup, CacheRefresh, CacheApply, PivotSearch, Panel, PivotRecords, LeadingBlock, TriangularSolve,
    Schur, Compression,
    // Results of a front
    Contribution, Export, FactorPack, Other,
    Count
};

enum class Counter {
    RowListsContained, RowListsMerged,  // sources of the rows of a front
    ExtendAddRunSources, ExtendAddRunRows,  // children assembled in contiguous runs
    CacheRows,
    BatchAttempts, BatchAccepted,  // panels of 1x1 pivots without a pivot search
    ContributionsMoved, ContributionEntriesCopied,
    Count
};

// Measured values of a run. All methods write into the same struct.
//
// Pass a pointer to it in the options to switch the detailed measurements on.
// With a null pointer nothing is measured and no clock is read. The times of a
// phase are summed over the threads, so they can be longer than the run. The
// steps of a run are measured by one thread.
class Profile {
public:
    Profile() { prepare(1); }

    // Make room for a team of threads. Not inside a parallel region.
    void prepare(int threads);

    // Called by any thread of the team
    void add(Phase phase, double seconds);
    void add(Counter counter, std::size_t count = 1);

    double      seconds(Phase phase) const;
    std::size_t count(Counter counter) const;

    static const char* name(Phase phase);
    static const char* name(Counter counter);

private:
    // One per thread, on its own cache lines
    struct alignas(64) Slot {
        std::array<double, static_cast<std::size_t>(Phase::Count)>        seconds{};
        std::array<std::size_t, static_cast<std::size_t>(Counter::Count)> counts{};
    };
    Slot& own_slot();

    std::vector<Slot> slots_;
};

// Splits the time of one thread into consecutive phases
class Stopwatch {
public:
    using Clock = std::chrono::steady_clock;

    explicit Stopwatch(Profile* profile) : profile_(profile) {
        if (profile_) { start_ = Clock::now(); }
    }

    // Add the time since the last lap to a phase
    void lap(Phase phase) {
        if (!profile_) { return; }
        const auto now = Clock::now();
        profile_->add(phase, std::chrono::duration<double>(now - start_).count());
        start_ = now;
    }

private:
    Profile*          profile_;
    Clock::time_point start_{};
};

// Adds the time until the end of the scope to a phase
class PhaseScope {
public:
    PhaseScope(Profile* profile, Phase phase) : watch_(profile), phase_(phase) {}
    ~PhaseScope() { watch_.lap(phase_); }
    PhaseScope(const PhaseScope&) = delete;
    PhaseScope& operator=(const PhaseScope&) = delete;

private:
    Stopwatch watch_;
    Phase     phase_;
};

} // namespace mf
