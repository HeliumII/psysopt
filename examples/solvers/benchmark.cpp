#include "solvers/models.hpp"
#include "physopt/solvers/solve.hpp"
#include <Eigen/Cholesky>
#include <iomanip>
#include <iostream>
#include <limits>

namespace {
using namespace physopt;
using namespace physopt::example;
using namespace physopt::solvers;

bool measure(const char *model, const char *algorithm, const Problem &problem, Backend backend,
             const std::optional<Vector> &expected, std::optional<double> expected_value) {
    SolveOptions opt;
    opt.backend = backend;
    opt.gradient_tol = 1e-7;
    opt.max_iterations = 50000;
    opt.max_evaluations = 1000000;
    const auto r = solve(problem, opt);
    std::optional<double> oracle_error;
    double residual = std::numeric_limits<double>::infinity(), value = residual;
    if (r.solution) {
        const Vector &x = *r.solution;
        value = problem.evaluate_objective(x);
        const Vector g = problem.evaluate_gradient(x);
        const auto box = problem.variable_bounds();
        residual = (x - (x - g).cwiseMax(box.lower()).cwiseMin(box.upper())).lpNorm<Eigen::Infinity>();
        if (expected) oracle_error = (x - *expected).lpNorm<Eigen::Infinity>();
    }
    const bool pass = r.status == TerminationStatus::Success && r.objective_value &&
                      std::abs(value - *r.objective_value) <= 1e-10 && residual <= 1.001e-7 &&
                      (!expected || (oracle_error && *oracle_error < 2e-6)) &&
                      (!expected_value || std::abs(value - *expected_value) < 1e-9);
    std::cout << model << ',' << algorithm << ',' << problem.dimension() << ',' << (pass ? "PASS" : "FAIL")
              << ',' << value << ',' << residual << ',';
    if (oracle_error) std::cout << *oracle_error;
    std::cout << ',' << r.iterations << ',' << r.evaluations << ',' << r.objective_evaluations << ','
              << r.gradient_evaluations << ',' << r.final_evaluations << ','
              << (r.elapsed ? r.elapsed->count() : 0) << '\n';
    if (!pass)
        std::cerr << model << " (" << algorithm << "): " << r.message << '\n';
    return pass;
}
} // namespace

int main() {
    using namespace physopt;
    using namespace physopt::example;
    using namespace physopt::solvers;
    std::cout << std::setprecision(15)
              << "model,backend,n,gate,objective,stationarity_inf,oracle_error_inf,iterations,evaluations,"
                 "objective_calls,gradient_calls,final_calls,elapsed_seconds\n";
    auto q = two_variable_problem(Landscape::Quadratic, Eigen::Vector2d(-2, 4));
    auto box = two_variable_problem(Landscape::Quadratic, Eigen::Vector2d(0.5, 3),
                                    Bounds(Eigen::Vector2d(0, 0), Eigen::Vector2d(2, 4)));
    auto dynamic = two_variable_problem(Landscape::TwoStepControl, Eigen::Vector2d(2, -1));
    bool ok = measure("quadratic", "GD", q, Backend::GradientDescent, Eigen::Vector2d(3, -1), 0);
    ok &= measure("box", "GD", box, Backend::GradientDescent, Eigen::Vector2d(2, 0), 3);
    ok &= measure("control", "GD", dynamic, Backend::GradientDescent, Eigen::Vector2d::Constant(1.0 / 3),
                  1.0 / 3);
    const auto backend = available(Backend::LBFGS) ? Backend::LBFGS : Backend::GradientDescent;
    const char* algorithm = name(backend);
    if (available(Backend::LBFGS)) {
        ok &= measure("quadratic", algorithm, q, backend, Eigen::Vector2d(3, -1), 0);
        ok &= measure("box", "LBFGSB", box, Backend::LBFGSB, Eigen::Vector2d(2, 0), 3);
        const double inf = std::numeric_limits<double>::infinity();
        auto fixed = two_variable_problem(Landscape::Quadratic, Eigen::Vector2d(1, 5),
                                          Bounds(Eigen::Vector2d(1, -inf), Eigen::Vector2d(1, inf)));
        ok &= measure("fixed", "LBFGSB", fixed, Backend::LBFGSB, Eigen::Vector2d(1, -1), 4);
    } else {
        for (const auto candidate : {Backend::LBFGS, Backend::LBFGSB}) {
            SolveOptions o;
            o.backend = candidate;
            const auto refused = solve(q,o);
            ok &= refused.status == TerminationStatus::UnsupportedCapability && refused.evaluations == 0;
        }
    }
    auto rosen = two_variable_problem(Landscape::Rosenbrock, Eigen::Vector2d(-1.2, 1));
    ok &= measure("rosenbrock", algorithm, rosen, backend, Eigen::Vector2d(1, 1), 0);
    constexpr Index n = 8;
    Matrix k = Matrix::Identity(n, n);
    k.diagonal(1).setConstant(0.25);
    k.diagonal(-1).setConstant(-0.5);
    const Vector b = k * Vector::LinSpaced(n, -0.5, 1);
    const Vector optimum =
        (k.transpose() * k + 0.1 * Matrix::Identity(n, n)).ldlt().solve(k.transpose() * b);
    ok &= measure("inverse", algorithm, inverse_problem(n), backend, optimum,
                  0.5 * (k * optimum - b).squaredNorm() + 0.05 * optimum.squaredNorm());
    ok &= measure("inverse_large", algorithm, inverse_problem(4096), backend, {}, {});
    return ok ? 0 : 1;
}
