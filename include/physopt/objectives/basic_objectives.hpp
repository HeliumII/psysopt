#pragma once

#include "physopt/core/objective.hpp"
#include "physopt/core/operator.hpp"

#include <memory>
#include <vector>

namespace physopt {

// 0.5 * ||x - center||^2.
class QuadraticObjective final : public Objective {
public:
    explicit QuadraticObjective(Vector center);
    bool supports_gradient() const noexcept override { return true; }

private:
    double do_evaluate(const Vector&, const ParameterView&) const override;
    Vector do_gradient(const Vector&, const ParameterView&) const override;
    Vector center_;
};

// 0.5 * ||F(x;p) - target||^2. Gradient requires only the model's VJP.
class SquaredL2Loss final : public Objective {
public:
    SquaredL2Loss(std::shared_ptr<const Operator> model, Vector target);
    bool supports_gradient() const noexcept override;

private:
    Vector residual(const Vector& x, const ParameterView& p) const;
    double do_evaluate(const Vector&, const ParameterView&) const override;
    Vector do_gradient(const Vector&, const ParameterView&) const override;
    std::shared_ptr<const Operator> model_;
    Vector target_;
};

struct WeightedTerm {
    double weight;
    std::shared_ptr<const Objective> objective;
};

// Finite weights may have either sign. Zero-weight terms are never evaluated.
// An empty sum on R^n is identically zero and has an n-dimensional zero gradient.
class WeightedSumObjective final : public Objective {
public:
    WeightedSumObjective(Index input_size, std::vector<WeightedTerm> terms);
    bool supports_gradient() const noexcept override;

private:
    double do_evaluate(const Vector&, const ParameterView&) const override;
    Vector do_gradient(const Vector&, const ParameterView&) const override;
    std::vector<WeightedTerm> terms_;
};

}  // namespace physopt
