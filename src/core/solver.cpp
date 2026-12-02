#include "physopt/core/solver.hpp"

#include <utility>

namespace physopt {
namespace {

using Clock = std::chrono::steady_clock;

std::optional<std::string> incompatibility(const Problem& problem, SolverCapabilities solver) {
    const bool bounds = problem.has_variable_bounds();
    const bool constraints = problem.constraint_size() != 0;
    if (!bounds && !constraints && !solver.unconstrained) {
        return "solver does not support unconstrained problems";
    }
    if (bounds && !solver.variable_bounds) {
        return "solver does not support variable bounds";
    }
    if (constraints && !solver.general_constraints) {
        return "solver does not support general constraints";
    }
    if (solver.requires_objective_gradient && !problem.supports_gradient()) {
        return "solver requires an objective gradient";
    }
    if (constraints && solver.requires_constraint_jvp && !problem.supports_constraint_jvp()) {
        return "solver requires a JVP for every constraint block";
    }
    if (constraints && solver.requires_constraint_vjp && !problem.supports_constraint_vjp()) {
        return "solver requires a VJP for every constraint block";
    }
    return std::nullopt;
}

Result rejected(TerminationStatus status, std::string reason, Clock::time_point start) {
    Result result;
    result.status = status;
    result.message = std::move(reason);
    result.elapsed = Clock::now() - start;
    return result;
}

}  // namespace

Result Solver::solve(const Problem& problem, const SolverOptions& options) const {
    const auto start = Clock::now();
    try {
        problem.validate();
    } catch (const std::invalid_argument& error) {
        return rejected(TerminationStatus::InvalidProblem, error.what(), start);
    }
    if (auto reason = incompatibility(problem, capabilities())) {
        return rejected(TerminationStatus::UnsupportedCapability, std::move(*reason), start);
    }
    auto result = do_solve(problem, options);
    result.elapsed = Clock::now() - start;
    return result;
}

}  // namespace physopt
