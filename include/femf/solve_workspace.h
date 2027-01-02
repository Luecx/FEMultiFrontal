/**
 * @file solve_workspace.h
 * @brief Memory of a solve that is kept between calls.
 */
#pragma once

#include "femf/detail/memory.h"

#include <cstddef>
#include <exception>
#include <vector>

namespace mf {

/**
 * @brief Buffers of one running solve.
 *
 * The vectors only grow, so a repeated solve allocates nothing. Factor::reserve
 * makes them large enough for the first one. Two solves that run at the same
 * time need two workspaces. The contents have no meaning between two calls.
 */
struct SolveWorkspace {
    std::vector<double>        y;           // right-hand side during the substitution
    std::vector<double>        x;           // QR: solution in ordered columns
    std::vector<double>        product;     // A x for the residual check
    std::vector<unsigned char> panel_width; // LLT: columns solved together

    // One private right-hand side per subtree task
    std::vector<memory::UninitializedValues> contributions;
    std::vector<std::exception_ptr>          errors;

    // QR: rows of one front, one buffer per thread
    std::vector<memory::UninitializedValues> fronts;
};

} // namespace mf
