#include "physopt/objectives/basic_objectives.hpp"
#include "core/validation.hpp"

#include <algorithm>
#include <cmath>
#include <utility>

namespace physopt {
namespace {
// Compensate the sum so a large residual does not absorb many small squares.
// Apply the factor before squaring to retain representable half-energies.
template<class Derived>
double half_squared_norm(const Eigen::MatrixBase<Derived>& residual) {
    double sum = 0, correction = 0;
    for (Index i = 0; i < residual.size(); ++i) {
        const double v = residual[i];
        const double term = (0.5 * v) * v;
        const double next = sum + term;
        correction += sum >= term ? (sum - next) + term : (term - next) + sum;
        sum = next;
    }
    return sum + correction;
}
} // namespace

QuadraticObjective::QuadraticObjective(Vector center)
    : Objective(center.size()), center_(std::move(center)) {
    if (!center_.allFinite()) {
        throw std::invalid_argument("quadratic center must be finite");
    }
}

double QuadraticObjective::do_evaluate(const Vector& x, const ParameterView&) const {
    return half_squared_norm(x - center_);
}

Vector QuadraticObjective::do_gradient(const Vector& x, const ParameterView&) const {
    return x - center_;
}

SquaredL2Loss::SquaredL2Loss(std::shared_ptr<const Operator> model, Vector target)
    : Objective(model ? model->input_size() : throw std::invalid_argument("L2 requires a model")),
      model_(std::move(model)), target_(std::move(target)) {
    detail::require_input(target_, model_->output_size(), "L2 target");
}

bool SquaredL2Loss::supports_gradient() const noexcept {
    return model_->capabilities().vjp;
}

Vector SquaredL2Loss::residual(const Vector& x, const ParameterView& p) const {
    return detail::checked_result(model_->forward(x, p) - target_, target_.size(), "L2 residual");
}

double SquaredL2Loss::do_evaluate(const Vector& x, const ParameterView& p) const {
    return half_squared_norm(residual(x, p));
}

Vector SquaredL2Loss::do_gradient(const Vector& x, const ParameterView& p) const {
    return model_->vjp(x, p, residual(x, p));
}

WeightedSumObjective::WeightedSumObjective(Index input_size, std::vector<WeightedTerm> terms)
    : Objective(input_size) {
    for (auto& term : terms) {
        if (!term.objective || !std::isfinite(term.weight)) {
            throw std::invalid_argument("weighted terms require a finite weight and an objective");
        }
        detail::require_size(term.objective->input_size(), input_size, "child objective");
        if (term.weight != 0.0) {
            terms_.push_back(std::move(term));
        }
    }
}

bool WeightedSumObjective::supports_gradient() const noexcept {
    return std::all_of(terms_.begin(), terms_.end(),
        [](const WeightedTerm& term) { return term.objective->supports_gradient(); });
}

double WeightedSumObjective::do_evaluate(const Vector& x, const ParameterView& p) const {
    double value = 0.0;
    for (const auto& term : terms_) {
        value += term.weight * term.objective->evaluate(x, p);
    }
    return value;
}

Vector WeightedSumObjective::do_gradient(const Vector& x, const ParameterView& p) const {
    Vector gradient = Vector::Zero(input_size());
    for (const auto& term : terms_) {
        gradient += term.weight * term.objective->gradient(x, p);
    }
    return gradient;
}

}  // namespace physopt
