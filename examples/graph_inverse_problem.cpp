#include "physopt/graph/graph.hpp"
#include "physopt/graph/ops.hpp"
#include "physopt/operators/convolution_operator.hpp"
#include "physopt/solvers/solve.hpp"
#include <optional>
#include "physopt/verification/problem_verifier.hpp"
#include "physopt/objectives/basic_objectives.hpp"
#include <Eigen/Cholesky>
#include <iomanip>
#include <iostream>

namespace {
using namespace physopt;
using namespace physopt::graph;
using namespace physopt::graph::ops;
constexpr double alpha = 0.4, lambda = 0.2;
VariableLayout variables(Index n) {
    VariableLayout layout;
    layout.add({"signal", {n}, Vector::Zero(n)});
    return layout;
}
// Exact change in this quadratic at x0+d, with its large constant f(x0) removed.
class IncrementalLoss final : public Objective {
public:
    IncrementalLoss(std::shared_ptr<const Operator> k, Vector g0)
        : Objective(g0.size()), k_(std::move(k)), g0_(std::move(g0)) {}
    bool supports_gradient() const noexcept override { return true; }
private:
    double do_evaluate(const Vector& d, const ParameterView& p) const override {
        return g0_.dot(d) + (1 + alpha) * k_->forward(d,p).squaredNorm() + lambda * d.squaredNorm();
    }
    Vector do_gradient(const Vector& d, const ParameterView& p) const override {
        const Vector kd = k_->forward(d,p);
        return g0_ + 2*(1+alpha)*k_->vjp(d,p,kd) + 2*lambda*d;
    }
    std::shared_ptr<const Operator> k_;
    Vector g0_;
};
bool run(Index n, bool use_reference_matrix) {
    auto k = std::make_shared<ConvolutionOperator>(n, Eigen::Vector3d(0.25, 1, -0.5));
    const Vector b = Vector::LinSpaced(n, -0.7, 1), c = Vector::LinSpaced(n, 1, 0.3);
    GraphBuilder graph(n);
    const auto x = graph.variable(0, n);
    const auto kx = graph.apply(k, {x});
    const auto bn = graph.constant(b), cn = graph.constant(c);
    const auto fit = graph.apply(squared_l2(n), {graph.apply(subtract(n), {kx, bn})});
    const auto other = graph.apply(squared_l2(n), {graph.apply(subtract(n), {kx, cn})});
    const auto reg = graph.apply(squared_l2(n), {x});
    const auto both = graph.apply(add(1), {fit, graph.apply(scale(1, alpha), {other})});
    const auto loss = graph.apply(add(1), {both, graph.apply(scale(1, lambda), {reg})});
    const auto plan = graph.compile({loss});
    Problem composed(variables(n), std::make_shared<GraphObjective>(plan));
    std::vector<WeightedTerm> terms = {{2, std::make_shared<SquaredL2Loss>(k, b)},
                                       {2 * alpha, std::make_shared<SquaredL2Loss>(k, c)},
                                       {2 * lambda, std::make_shared<QuadraticObjective>(Vector::Zero(n))}};
    Problem hand(variables(n), std::make_shared<WeightedSumObjective>(n, terms));
    const Vector initial = Vector::LinSpaced(n, 0.05, 0.3);
    const double df = std::abs(composed.evaluate_objective(initial) - hand.evaluate_objective(initial));
    const double dg =
        (composed.evaluate_gradient(initial) - hand.evaluate_gradient(initial)).lpNorm<Eigen::Infinity>();
    verification::VerificationOptions vo;
    vo.settings.random_directions = 2;
    vo.settings.block_probes = false;
    const auto verified = verification::verify_problem(composed, initial, vo);
    solvers::SolveOptions o;
    o.backend = solvers::available(solvers::Backend::LBFGS) ? solvers::Backend::LBFGS
                                                            : solvers::Backend::GradientDescent;
    o.gradient_tol = 1e-7;
    const auto a = solvers::solve(composed, o), baseline = solvers::solve(hand, o);
    if (!a.solution || !baseline.solution)
        return false;
    Vector hand_x = *baseline.solution;
    std::optional<solvers::SolveResult> refinement;
    if (baseline.status == TerminationStatus::LineSearchFailed || baseline.status == TerminationStatus::Stalled) {
        // Only this known quadratic admits this exact expansion. Retain the first solve's outcome.
        Problem delta(variables(n), std::make_shared<IncrementalLoss>(k, hand.evaluate_gradient(hand_x)));
        auto remaining = o;
        remaining.max_iterations -= baseline.iterations;
        remaining.max_evaluations -= baseline.evaluations;
        refinement = solvers::solve(delta, remaining);
        if (refinement->solution) hand_x += *refinement->solution;
    }
    const bool hand_success = (refinement ? refinement->status : baseline.status) == TerminationStatus::Success;
    const double hand_residual = hand.evaluate_gradient(hand_x).lpNorm<Eigen::Infinity>();
    const double final_value_gap = std::abs(hand.evaluate_objective(hand_x)-composed.evaluate_objective(*a.solution));
    const double gap = (*a.solution - hand_x).lpNorm<Eigen::Infinity>();
    double oracle_error = 0;
    if (use_reference_matrix) {
        Matrix matrix = Matrix::Identity(n, n);
        matrix.diagonal(1).setConstant(0.25);
        matrix.diagonal(-1).setConstant(-0.5);
        Vector oracle = ((1 + alpha) * matrix.transpose() * matrix + lambda * Matrix::Identity(n, n))
                            .ldlt()
                            .solve(matrix.transpose() * (b + alpha * c));
        oracle_error = (*a.solution - oracle).lpNorm<Eigen::Infinity>();
    }
    const bool ok = a.status == TerminationStatus::Success &&
                    hand_success && hand_residual <= o.gradient_tol && final_value_gap < 1e-9 &&
                    verified.summary() == verification::Status::Pass && df < 1e-9 && dg < 1e-11 &&
                    gap < 2e-6 && oracle_error < 2e-6;
    std::cout << n << ',' << solvers::name(o.backend) << ',' << verification::name(verified.summary())
              << ',' << solvers::name(a.status) << ',' << solvers::name(baseline.status) << ','
              << (refinement ? solvers::name(refinement->status) : "NOT_NEEDED") << ','
              << df << ',' << dg << ',' << gap << ',';
    if (use_reference_matrix)
        std::cout << oracle_error;
    if (!ok) std::cerr << "graph: " << a.message << "; hand: " << baseline.message << '\n';
    std::cout << ',' << *a.projected_gradient_norm << ',' << *baseline.projected_gradient_norm
              << ',' << hand_residual << ',' << final_value_gap << ',' << a.iterations << ',' << a.evaluations
              << ',' << baseline.evaluations << ',' << (refinement ? refinement->evaluations : 0) << ','
              << (ok ? "PASS" : "FAIL") << '\n';
    return ok;
}
} // namespace
int main() {
    std::cout << std::setprecision(15)
              << "n,backend,verification,graph_status,hand_cold_status,hand_refinement_status,initial_value_gap,"
                 "initial_gradient_gap,solution_gap,dense_oracle_error,graph_stationarity,hand_cold_stationarity,"
                 "hand_final_stationarity,final_value_gap,graph_iterations,graph_evaluations,hand_cold_evaluations,"
                 "hand_refinement_evaluations,gate\n";
    bool ok = run(8, true);
    ok &= run(4096, false);
    return ok ? 0 : 1;
}
