#pragma once

#include "physopt/core/types.hpp"

#include <chrono>
#include <cstddef>
#include <optional>
#include <string>

namespace physopt {

enum class TerminationStatus {
    Success, MaxIterations, InvalidProblem, UnsupportedCapability,
    NumericalFailure, Infeasible, NotImplemented,
    MaxEvaluations, TimeLimit, LineSearchFailed, Cancelled, CallbackFailure,
    VerificationFailed, Stalled
};

// Counters count work actually performed. Diagnostics and the solution are
// present only when computed. A future solver must document its success criterion.
struct Result {
    TerminationStatus status = TerminationStatus::NotImplemented;
    std::string message = "No solve has been performed";
    std::optional<Vector> solution;
    std::optional<double> objective_value;
    std::optional<double> constraint_violation;
    std::optional<double> gradient_norm;
    std::size_t iterations = 0;
    std::size_t evaluations = 0;
    std::optional<std::chrono::duration<double>> elapsed;
};

}  // namespace physopt
