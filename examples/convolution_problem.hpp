#pragma once

#include "physopt/core/problem.hpp"
#include "physopt/objectives/basic_objectives.hpp"
#include "physopt/operators/callback_operator.hpp"
#include "physopt/operators/convolution_operator.hpp"
#include "physopt/operators/nonlinear_operator.hpp"

#include <utility>

namespace physopt::example {

// Shared by the runnable example and its independent dense-reference test.
inline Problem make_convolution_problem(std::shared_ptr<const ConvolutionOperator> convolution =
    std::make_shared<ConvolutionOperator>(4, Eigen::Vector4d(0.5, 1, -0.25, 0.75))) {
    VariableLayout variables;
    const Bounds box(Vector::Zero(2), Vector::Ones(2));
    variables.add({"left", {2}, Eigen::Vector2d(0.25, 0.5), box});
    variables.add({"right", {2}, Eigen::Vector2d(0.75, 0.375), box});

    auto fit = std::make_shared<SquaredL2Loss>(convolution, Eigen::Vector4d(0.25, 0.5, 1, 0.125));
    auto regularizer = std::make_shared<QuadraticObjective>(Vector::Zero(4));
    auto objective = std::make_shared<WeightedSumObjective>(
        4, std::vector<WeightedTerm>{{1.0, fit}, {0.25, regularizer}});

    auto sum = std::make_shared<CallbackOperator>(4, 1,
        [](const Vector& x, const ParameterView&) -> Vector { return Vector::Constant(1, x.sum()); },
        [](const Vector&, const ParameterView&, const Vector& v) -> Vector {
            return Vector::Constant(1, v.sum());
        },
        [](const Vector& x, const ParameterView&, const Vector& w) -> Vector {
            return Vector::Constant(x.size(), w[0]);
        }, true);
    Constraint total(sum, Bounds(Vector::Constant(1, 2), Vector::Constant(1, 2)));
    Constraint squares(std::make_shared<NonlinearOperator>(4),
                       Bounds(Vector::Zero(4), Vector::Constant(4, 0.64)));
    return Problem(std::move(variables), objective, {total, squares});
}

}  // namespace physopt::example
