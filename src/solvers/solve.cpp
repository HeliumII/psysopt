#include "solvers/context.hpp"
#include "physopt/verification/objective_verifier.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <utility>

namespace physopt::solvers {
namespace {
using detail::SolveContext;
using Status = TerminationStatus;

template<class F>
auto model_call(F&& f) -> decltype(f()) {
    try {
        return f();
    } catch (const NonFiniteResult& e) {
        SolveContext::stop(Status::NumericalFailure, e.what());
    } catch (const DimensionError& e) {
        SolveContext::stop(Status::NumericalFailure, e.what());
    } catch (const std::exception& e) {
        SolveContext::stop(Status::CallbackFailure, e.what());
    } catch (...) {
        SolveContext::stop(Status::CallbackFailure, "model threw a non-standard exception");
    }
}

Vector project(const Vector& x, const Bounds& bounds) {
    return x.cwiseMax(bounds.lower()).cwiseMin(bounds.upper());
}

double stationarity(const Vector& x, const Vector& g, const Bounds& box) {
    // Equivalent to x - project(x-g), without losing small gradients at a large x.
    return g.cwiseMax(x - box.upper()).cwiseMin(x - box.lower()).lpNorm<Eigen::Infinity>();
}

void validate(const SolveOptions& o) {
    if (!(o.gradient_tol >= 0 && std::isfinite(o.gradient_tol)) ||
        !(o.step_tol >= 0 && std::isfinite(o.step_tol)) ||
        !(o.function_tol >= 0 && std::isfinite(o.function_tol)) ||
        !(o.initial_step > 0 && std::isfinite(o.initial_step)) ||
        o.history_size < 1 || o.max_linesearch < 1 ||
        (o.time_budget && !(o.time_budget->count() >= 0 && std::isfinite(o.time_budget->count()))))
        SolveContext::stop(Status::InvalidProblem, "invalid solver tolerance, budget or backend option");
}

class SnapshotObjective final : public Objective {
public:
    explicit SnapshotObjective(const SolveContext& ctx) : Objective(ctx.problem.dimension()), ctx_(ctx) {}
    bool supports_gradient() const noexcept override { return true; }
    const std::optional<detail::Stopped>& interruption() const { return interruption_; }
private:
    const SolveContext& ctx_;
    mutable std::optional<detail::Stopped> interruption_;
    void check() const {
        if (interruption_)
            throw *interruption_;
        try {
            ctx_.check_interrupt();
        } catch (const detail::Stopped& s) {
            interruption_ = s;
            throw;
        }
    }
    double do_evaluate(const Vector& x, const ParameterView& p) const override {
        check();
        return ctx_.problem.evaluate_objective(x, p);
    }
    Vector do_gradient(const Vector& x, const ParameterView& p) const override {
        check();
        return ctx_.problem.evaluate_gradient(x, p);
    }
};

void preflight(SolveContext& ctx, const Vector& x) {
    verification::VerificationOptions options;
    options.bounds = ctx.bounds;
    options.settings.allow_one_sided = true;
    options.settings.required.insert(verification::Check::Gradient);
    const SnapshotObjective objective(ctx);
    const auto report = verification::verify_objective(objective, x, ctx.parameters, options);
    ctx.result.preflight_status = report.summary();
    ctx.result.preflight_calls = report.calls;
    if (objective.interruption())
        throw *objective.interruption();
    ctx.check_interrupt();
    if (report.summary() != verification::Status::Pass)
        ctx.stop(Status::VerificationFailed, std::string("objective gradient preflight: ") +
                                              verification::name(report.summary()));
}

void gradient_descent(SolveContext& ctx, Vector x) {
    Vector g;
    double f = ctx.value_gradient(x, g);
    ctx.accept(x, f, g);
    for (;;) {
        double alpha = ctx.options.initial_step;
        bool accepted = false;
        for (int trial = 0; trial < ctx.options.max_linesearch; ++trial, alpha *= 0.5) {
            ctx.check_interrupt();
            const Vector candidate = project(x - alpha * g, ctx.bounds);
            if (!candidate.allFinite())
                continue;
            const Vector displacement = candidate - x;
            const double step_norm = displacement.stableNorm();
            if (step_norm <= ctx.options.step_tol)
                ctx.stop(Status::LineSearchFailed, "projected Armijo step reached the absolute step floor");
            const double slope = g.dot(displacement);
            if (!(slope < 0 && std::isfinite(slope)))
                continue;
            const double next = ctx.value(candidate);
            if (next <= f + 1e-4 * slope) {
                g = ctx.gradient(candidate);
                x = candidate;
                f = next;
                ctx.accept(x, f, g);
                accepted = true;
                break;
            }
        }
        if (!accepted)
            ctx.stop(Status::LineSearchFailed, "projected Armijo search exhausted its trials");
    }
}
} // namespace

namespace detail {
SolveContext::SolveContext(const Problem& p, const SolveOptions& o, SolveResult& r)
    : problem(p), options(o), result(r), parameters(p.parameters().snapshot()), bounds(p.variable_bounds()) {
    result.parameter_version = parameters.version();
}
void SolveContext::stop(Status status, std::string message) {
    throw Stopped{status, std::move(message)};
}
void SolveContext::check_interrupt() const {
    if (options.time_budget && Clock::now() - start >= *options.time_budget)
        stop(Status::TimeLimit, "wall-clock budget reached");
    if (options.cancelled) {
        bool cancel;
        try {
            cancel = options.cancelled();
        } catch (const std::exception& e) {
            stop(Status::CallbackFailure, e.what());
        } catch (...) {
            stop(Status::CallbackFailure, "cancellation callback threw");
        }
        if (cancel)
            stop(Status::Cancelled, "caller requested cancellation");
    }
}
void SolveContext::reserve_call() {
    check_interrupt();
    if (result.evaluations >= options.max_evaluations)
        stop(Status::MaxEvaluations, "optimization evaluation budget reached");
    ++result.evaluations;
}
double SolveContext::value(const Vector& x) {
    reserve_call();
    ++result.objective_evaluations;
    return model_call([&] { return problem.evaluate_objective(x, parameters); });
}
Vector SolveContext::gradient(const Vector& x) {
    reserve_call();
    ++result.gradient_evaluations;
    return model_call([&] { return problem.evaluate_gradient(x, parameters); });
}
double SolveContext::value_gradient(const Vector& x, Vector& grad) {
    ++result.joint_requests;
    if (problem.supports_joint_evaluation() && options.max_evaluations - result.evaluations >= 2) {
        check_interrupt();
        result.evaluations += 2;
        ++result.objective_evaluations;
        ++result.gradient_evaluations;
        auto both = model_call([&] { return problem.value_and_grad(x, parameters); });
        check_interrupt();
        grad = std::move(both.gradient);
        return both.value;
    }
    const double f = value(x);
    grad = gradient(x);
    return f;
}
void SolveContext::diagnostics(const Vector& x, double f, const Vector& grad) {
    if (x.size() != bounds.size() || grad.size() != x.size() ||
        !x.allFinite() || !grad.allFinite() || !std::isfinite(f))
        stop(Status::NumericalFailure, "invalid backend point, value or gradient");
    const double violation = (project(x, bounds) - x).lpNorm<Eigen::Infinity>();
    if (violation != 0)
        stop(Status::Infeasible, "backend returned an iterate outside the variable bounds");
    result.solution = x;
    result.objective_value = f;
    result.gradient_norm = grad.lpNorm<Eigen::Infinity>();
    result.constraint_violation = violation;
    result.projected_gradient_norm = stationarity(x, grad, bounds);
    last_gradient_ = grad;
}
void SolveContext::accept(const Vector& x, double f, const Vector& grad) {
    const bool initial = !result.solution;
    const double step = initial ? 0 : (x - *result.solution).stableNorm();
    const double objective_change = initial ? 0 : std::abs(f - *result.objective_value);
    diagnostics(x, f, grad);
    if (!initial)
        ++result.iterations;
    const IterationRecord record{result.iterations, f, *result.projected_gradient_norm, step,
                                 result.evaluations, std::chrono::duration<double>(Clock::now()-start).count()};
    if (options.save_history)
        result.history.push_back(record);
    check_interrupt();
    if (options.observer) {
        bool proceed;
        try {
            proceed = options.observer(record);
        } catch (const std::exception& e) {
            stop(Status::CallbackFailure, e.what());
        } catch (...) {
            stop(Status::CallbackFailure, "iteration observer threw");
        }
        if (!proceed)
            stop(Status::Cancelled, "iteration observer requested cancellation");
    }
    check_interrupt();
    if (*result.projected_gradient_norm <= options.gradient_tol)
        stop(Status::Success, "projected-gradient infinity norm satisfies the absolute tolerance");
    if (result.iterations >= options.max_iterations)
        stop(Status::MaxIterations, "accepted iteration budget reached");
    if (!initial && (step <= options.step_tol ||
        (options.function_tol > 0 && objective_change <= options.function_tol)))
        stop(Status::Stalled, "accepted step or objective change reached its absolute tolerance");
}
void SolveContext::confirm() {
    if (!result.solution || result.status == Status::Cancelled || result.status == Status::TimeLimit)
        return;
    check_interrupt();
    const Vector x = *result.solution;
    ++result.final_evaluations;
    const double f = model_call([&] { return problem.evaluate_objective(x, parameters); });
    check_interrupt();
    ++result.final_evaluations;
    const Vector g = model_call([&] { return problem.evaluate_gradient(x, parameters); });
    const bool repeatable = (f == *result.objective_value) && (g.array() == last_gradient_.array()).all();
    diagnostics(x, f, g);
    check_interrupt();
    if (result.status == Status::Success && (!repeatable || *result.projected_gradient_norm > options.gradient_tol))
        stop(Status::NumericalFailure, "independent final evaluation did not confirm the accepted solution");
}
} // namespace detail

bool available(Backend backend) noexcept {
    if (backend == Backend::GradientDescent)
        return true;
#ifdef PHYSOPT_HAS_LBFGSPP
    return backend == Backend::LBFGS || backend == Backend::LBFGSB;
#else
    return false;
#endif
}

const char* name(Backend backend) noexcept {
    switch (backend) {
    case Backend::GradientDescent: return "GradientDescent";
    case Backend::LBFGS: return "LBFGS";
    case Backend::LBFGSB: return "LBFGSB";
    }
    return "unknown";
}
const char* name(Status status) noexcept {
    switch (status) {
    case Status::Success: return "Success";
    case Status::MaxIterations: return "MaxIterations";
    case Status::InvalidProblem: return "InvalidProblem";
    case Status::UnsupportedCapability: return "UnsupportedCapability";
    case Status::NumericalFailure: return "NumericalFailure";
    case Status::Infeasible: return "Infeasible";
    case Status::NotImplemented: return "NotImplemented";
    case Status::MaxEvaluations: return "MaxEvaluations";
    case Status::TimeLimit: return "TimeLimit";
    case Status::LineSearchFailed: return "LineSearchFailed";
    case Status::Cancelled: return "Cancelled";
    case Status::CallbackFailure: return "CallbackFailure";
    case Status::VerificationFailed: return "VerificationFailed";
    case Status::Stalled: return "Stalled";
    }
    return "unknown";
}

SolveResult solve(const Problem& problem, const SolveOptions& supplied) {
    const auto start = SolveContext::Clock::now();
    SolveResult r;
    try {
        problem.validate();
    } catch (const std::invalid_argument& e) {
        r.status = Status::InvalidProblem;
        r.message = e.what();
        r.elapsed = SolveContext::Clock::now() - start;
        return r;
    }
    SolveContext ctx(problem, supplied, r);
    const auto& options = ctx.options;
    try {
        validate(options);
        if (!available(options.backend))
            ctx.stop(Status::UnsupportedCapability, "selected backend is unavailable in this build");
        if (problem.constraint_size() != 0)
            ctx.stop(Status::UnsupportedCapability, "selected backend does not support general constraints");
        if (!problem.supports_gradient())
            ctx.stop(Status::UnsupportedCapability, "selected backend requires an objective gradient");
        if (options.backend == Backend::LBFGS && ctx.bounds.has_finite_bound())
            ctx.stop(Status::UnsupportedCapability, "LBFGS requires unbounded variables");
        Vector x = options.initial ? *options.initial : problem.initial();
        if (x.size() != problem.dimension() || !x.allFinite())
            ctx.stop(Status::InvalidProblem, "initial point has invalid dimension or non-finite values");
        const Vector feasible = project(x, ctx.bounds);
        if ((x.array() != feasible.array()).any()) {
            if (!options.project_initial)
                ctx.stop(Status::Infeasible, "initial point violates variable bounds");
            x = feasible;
            r.initial_projected = true;
        }
        ctx.check_interrupt();
        if (options.preflight)
            preflight(ctx, x);
        if (options.backend == Backend::GradientDescent)
            gradient_descent(ctx, x);
#ifdef PHYSOPT_HAS_LBFGSPP
        else
            detail::run_lbfgs(ctx, x, options.backend == Backend::LBFGSB);
#endif
        if (r.status == Status::NotImplemented)
            ctx.stop(Status::NumericalFailure, "backend returned without a termination status");
    } catch (const detail::Stopped& s) {
        r.status = s.status;
        r.message = s.message;
    } catch (const std::invalid_argument& e) {
        r.status = Status::InvalidProblem;
        r.message = e.what();
    } catch (const std::exception& e) {
        r.status = Status::NumericalFailure;
        r.message = e.what();
    }
    try {
        ctx.confirm();
    } catch (const detail::Stopped& s) {
        r.status = s.status;
        r.message = s.message;
    }
    r.elapsed = SolveContext::Clock::now() - start;
    return r;
}
} // namespace physopt::solvers
