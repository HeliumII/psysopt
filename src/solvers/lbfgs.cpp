#include "solvers/context.hpp"

#include <LBFGS.h>
#include <LBFGSB.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <type_traits>

namespace physopt::solvers::detail {
namespace {

struct BackendFunction {
    SolveContext& ctx;
    bool bounded;
    bool initial = true;

    double operator()(Vector& x, Vector& gradient) {
        // The maximum admissible step may round one or two ulps outside a bound.
        // Keep the backend iterate and the evaluated point identical.
        if (bounded) {
            for (Index i = 0; i < x.size(); ++i) {
                if (!std::isfinite(x[i]))
                    ctx.stop(TerminationStatus::NumericalFailure, "LBFGS++ returned a nonfinite trial point");
                const double clipped = std::clamp(x[i], ctx.bounds.lower()[i], ctx.bounds.upper()[i]);
                if (clipped == x[i])
                    continue;
                const double tolerance = 8 * std::numeric_limits<double>::epsilon() *
                                         std::max(1.0, std::abs(clipped));
                if (std::abs(x[i] - clipped) > tolerance)
                    ctx.stop(TerminationStatus::NumericalFailure, "LBFGS-B trial point violates bounds");
                x[i] = clipped;
            }
        }
        const double value = ctx.value_gradient(x, gradient);
        if (initial) {
            initial = false;
            ctx.accept(x, value, gradient);
        }
        return value;
    }
};

// Delegate the entire step selection to the upstream line search. Only its
// successful return denotes an accepted outer iteration.
template <typename Scalar>
struct ObservedLineSearch {
    template <typename Parameters>
    static void LineSearch(BackendFunction& fun, const Parameters& parameters, const Vector& previous,
                           const Vector& direction, const Scalar& maximum, Scalar& step, Scalar& value,
                           Vector& gradient, Scalar& derivative, Vector& x) {
        try {
            if constexpr (std::is_same_v<Parameters, LBFGSpp::LBFGSParam<Scalar>>)
                LBFGSpp::LineSearchNocedalWright<Scalar>::LineSearch(
                    fun, parameters, previous, direction, maximum, step, value, gradient, derivative, x);
            else
                LBFGSpp::LineSearchMoreThuente<Scalar>::LineSearch(
                    fun, parameters, previous, direction, maximum, step, value, gradient, derivative, x);
        } catch (const std::logic_error& error) {
            fun.ctx.result.backend_message = error.what();
            fun.ctx.stop(TerminationStatus::LineSearchFailed, error.what());
        } catch (const std::runtime_error& error) {
            fun.ctx.result.backend_message = error.what();
            fun.ctx.stop(TerminationStatus::LineSearchFailed, error.what());
        }
        fun.ctx.accept(x, value, gradient);
    }
};

template <typename Parameters>
Parameters parameters_for(const SolveOptions& options) {
    Parameters p;
    p.m = static_cast<int>(options.history_size);
    p.max_linesearch = options.max_linesearch;
    // The context applies a common stationarity test and iteration budget at
    // each accepted point. Disable the backend's alternative stop conditions.
    p.past = 0;
    p.epsilon = 0;
    p.epsilon_rel = 0;
    p.max_iterations = 0;
    return p;
}
} // namespace

void run_lbfgs(SolveContext& ctx, Vector initial, bool bounded) {
    constexpr int index_limit = std::numeric_limits<int>::max();
    if (initial.size() > index_limit || ctx.options.history_size > index_limit / 2 ||
        ctx.options.max_iterations > index_limit - 1)
        ctx.stop(TerminationStatus::InvalidProblem, "LBFGS++ integer index range exceeded");

    BackendFunction fun{ctx, bounded};
    double value = 0;
    ctx.result.backend_message = bounded ? "LBFGS++ L-BFGS-B, More-Thuente line search"
                                         : "LBFGS++ L-BFGS, Nocedal-Wright line search";
    if (bounded) {
        const auto p = parameters_for<LBFGSpp::LBFGSBParam<double>>(ctx.options);
        LBFGSpp::LBFGSBSolver<double, ObservedLineSearch> backend(p);
        ctx.result.backend_code = backend.minimize(fun, initial, value, ctx.bounds.lower(), ctx.bounds.upper());
    } else {
        const auto p = parameters_for<LBFGSpp::LBFGSParam<double>>(ctx.options);
        LBFGSpp::LBFGSSolver<double, ObservedLineSearch> backend(p);
        ctx.result.backend_code = backend.minimize(fun, initial, value);
    }
    // Normal PhysOpt convergence is intercepted by accept(). A native return
    // on its own only supplies an iteration count.
    ctx.stop(TerminationStatus::Stalled, "LBFGS++ returned before PhysOpt stationarity was satisfied");
}
} // namespace physopt::solvers::detail
