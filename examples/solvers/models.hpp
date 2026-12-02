#pragma once

#include "physopt/core/problem.hpp"
#include "physopt/objectives/basic_objectives.hpp"
#include "physopt/operators/convolution_operator.hpp"

namespace physopt::example {
enum class Landscape { Quadratic, Rosenbrock, TwoStepControl };

class TwoVariableObjective final : public Objective {
public:
    explicit TwoVariableObjective(Landscape kind) : Objective(2), kind_(kind) {}
    bool supports_gradient() const noexcept override { return true; }

private:
    double do_evaluate(const Vector& x, const ParameterView&) const override {
        const double a = x[0], b = x[1];
        if (kind_ == Landscape::Quadratic)
            return (a-3)*(a-3) + 2*(b+1)*(b+1);
        if (kind_ == Landscape::Rosenbrock)
            return (1-a)*(1-a) + 100*(b-a*a)*(b-a*a);
        const double terminal = a + b - 1;
        return terminal*terminal + a*a + b*b;
    }
    Vector do_gradient(const Vector& x, const ParameterView&) const override {
        const double a = x[0], b = x[1];
        if (kind_ == Landscape::Quadratic)
            return Eigen::Vector2d(2*(a-3), 4*(b+1));
        if (kind_ == Landscape::Rosenbrock)
            return Eigen::Vector2d(2*(a-1) - 400*a*(b-a*a), 200*(b-a*a));
        const double terminal = a + b - 1;
        return Eigen::Vector2d(2*(terminal+a), 2*(terminal+b));
    }
    Landscape kind_;
};

inline Problem two_variable_problem(Landscape kind, Vector initial, std::optional<Bounds> box = {}) {
    VariableLayout layout;
    layout.add({"x", {2}, std::move(initial), std::move(box)});
    return Problem(std::move(layout), std::make_shared<TwoVariableObjective>(kind));
}

inline Vector inverse_data(Index n) {
    const Vector truth = Vector::LinSpaced(n, -0.5, 1);
    Vector b = truth;
    for (Index i = 0; i < n; ++i) {
        if (i > 0) b[i] -= 0.5 * truth[i-1];
        if (i+1 < n) b[i] += 0.25 * truth[i+1];
    }
    return b;
}

inline Problem inverse_problem(Index n) {
    auto op = std::make_shared<ConvolutionOperator>(n, Eigen::Vector3d(0.25, 1, -0.5));
    auto fit = std::make_shared<SquaredL2Loss>(op, inverse_data(n));
    auto reg = std::make_shared<QuadraticObjective>(Vector::Zero(n));
    VariableLayout layout;
    layout.add({"signal", {n}, Vector::Zero(n)});
    return Problem(std::move(layout), std::make_shared<WeightedSumObjective>(
        n, std::vector<WeightedTerm>{{1, fit}, {0.1, reg}}));
}
} // namespace physopt::example
