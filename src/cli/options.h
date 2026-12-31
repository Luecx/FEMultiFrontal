#pragma once

#include "cli/report.h"
#include "femf/factor_options.h"

#include <string>

namespace mf::cli {

// Command line of mfsolve
struct Options {
    std::string   matrix;
    std::string   convert_to;            // only write the matrix to this file
    Factorization method         = Factorization::LLT;
    int           threads        = 1;
    bool          natural        = false; // keep the given ordering
    int           block_size     = 0;     // 0: default of the method
    int           supernode_size = 0;
    double        rank_tolerance = 0.0;   // 0: default of the method
    double        pivot_tolerance = 0.0;
    bool          minimum_norm   = false;
    bool          analyze_only   = false;
    bool          profile        = false;
    bool          help           = false;
    OutputFormat  output         = OutputFormat::Text;
};

extern const char* const usage;

// Throws if an option is unknown, incomplete or not available for the method
Options parse_options(int argc, char** argv);

} // namespace mf::cli
