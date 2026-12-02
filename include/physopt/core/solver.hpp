#pragma once

#include "physopt/core/problem.hpp"
#include "physopt/core/result.hpp"

namespace physopt {

struct SolverCapabilities {
    bool unconstrained = false;
    bool variable_bounds = false;
    bool general_constraints = false;
    // False means this product is optional for the solver's chosen mode.
    bool requires_objective_gradient = false;
    bool requires_constraint_jvp = false;
    bool requires_constraint_vjp = false;
};

struct SolverOptions {
    std::optional<std::size_t> max_iterations;
};

// solve() validates the structure and capabilities before dispatch. Incompatible
// problems return a reason and zero evaluations. elapsed includes preflight.
// Exceptions thrown inside do_solve propagate to the caller.
class Solver {
public:
    virtual ~Solver() = default;
    virtual SolverCapabilities capabilities() const noexcept = 0;
    Result solve(const Problem& problem, const SolverOptions& options = {}) const;

protected:
    virtual Result do_solve(const Problem& problem, const SolverOptions& options) const = 0;
};

}  // namespace physopt
