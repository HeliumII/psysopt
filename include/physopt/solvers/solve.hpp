#pragma once

#include "physopt/core/problem.hpp"
#include "physopt/core/result.hpp"
#include "physopt/verification/report.hpp"

#include <functional>

namespace physopt::solvers {

enum class Backend { GradientDescent, LBFGS, LBFGSB };

struct IterationRecord {
    std::size_t iteration;
    double objective, projected_gradient_norm, step_norm;
    std::size_t evaluations;
    double elapsed_seconds;
};

struct SolveOptions {
    Backend backend = Backend::GradientDescent;
    std::optional<Vector> initial;
    bool project_initial = false;
    std::size_t max_iterations = 1000, max_evaluations = 10000;
    double gradient_tol = 1e-6; // absolute infinity norm of the unit projected gradient
    double initial_step = 1, step_tol = 1e-16, function_tol = 0;
    int history_size = 8, max_linesearch = 50;
    std::optional<std::chrono::duration<double>> time_budget;
    bool preflight = false, save_history = false;
    std::function<bool()> cancelled;
    // Called at the initial accepted point and every accepted step. False requests cancellation.
    std::function<bool(const IterationRecord&)> observer;
};

struct SolveResult : Result {
    std::optional<double> projected_gradient_norm;
    std::optional<std::uint64_t> parameter_version;
    std::optional<int> backend_code;
    std::string backend_message;
    bool initial_projected = false;
    // evaluations is objective_evaluations + gradient_evaluations during optimization.
    // Independent final checks and optional derivative preflight have separate counters.
    std::size_t objective_evaluations = 0, gradient_evaluations = 0;
    std::size_t joint_requests = 0, final_evaluations = 0;
    verification::Counts preflight_calls{};
    std::optional<verification::Status> preflight_status;
    std::vector<IterationRecord> history;
};

SolveResult solve(const Problem& problem, const SolveOptions& options = {});
bool available(Backend backend) noexcept;
const char* name(Backend backend) noexcept;
const char* name(TerminationStatus status) noexcept;

} // namespace physopt::solvers
