#pragma once
#include "physopt/solvers/solve.hpp"

namespace physopt::solvers::detail {

struct Stopped {
    TerminationStatus status;
    std::string message;
};

class SolveContext {
public:
    using Clock = std::chrono::steady_clock;
    SolveContext(const Problem& problem, const SolveOptions& options, SolveResult& result);

    const Problem& problem;
    const SolveOptions options;
    SolveResult& result;
    const ParameterView parameters;
    const Bounds bounds;
    const Clock::time_point start = Clock::now();
    void check_interrupt() const;
    double value(const Vector& x);
    Vector gradient(const Vector& x);
    double value_gradient(const Vector& x, Vector& grad);
    void accept(const Vector& x, double f, const Vector& grad);
    void confirm();
    [[noreturn]] static void stop(TerminationStatus status, std::string message);
private:
    void reserve_call();
    void diagnostics(const Vector& x, double f, const Vector& grad);
    Vector last_gradient_;
};

void run_lbfgs(SolveContext& ctx, Vector initial, bool bounded);

} // namespace physopt::solvers::detail
