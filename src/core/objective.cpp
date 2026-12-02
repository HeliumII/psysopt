#include "physopt/core/objective.hpp"
#include "core/validation.hpp"

#include <cmath>
#include <utility>

namespace physopt {
namespace {
double checked_value(double value) {
    if (!std::isfinite(value)) throw NonFiniteResult("non-finite objective value");
    return value;
}
} // namespace

Objective::Objective(Index input_size) : input_size_(input_size) {
    if (input_size <= 0) {
        throw std::invalid_argument("objective input size must be positive");
    }
}

double Objective::evaluate(const Vector& x, const ParameterView& p) const {
    detail::require_input(x, input_size_, "objective input");
    return checked_value(do_evaluate(x, p));
}

Vector Objective::gradient(const Vector& x, const ParameterView& p) const {
    detail::require_input(x, input_size_, "objective input");
    if (!supports_gradient()) {
        throw UnsupportedCapability("objective has no gradient");
    }
    return detail::checked_result(do_gradient(x, p), input_size_, "objective gradient");
}

Vector Objective::do_gradient(const Vector&, const ParameterView&) const {
    throw UnsupportedCapability("objective has no gradient implementation");
}

ValueGradient Objective::value_and_grad(const Vector& x, const ParameterView& p) const {
    detail::require_input(x, input_size_, "objective input");
    if (!supports_gradient()) throw UnsupportedCapability("objective has no gradient");
    if (!supports_joint_evaluation()) {
        // Validate the value before invoking the second callback.
        const double value = checked_value(do_evaluate(x, p));
        return {value, detail::checked_result(do_gradient(x, p), input_size_, "objective gradient")};
    }
    auto result = do_value_and_grad(x, p);
    return {checked_value(result.value),
            detail::checked_result(std::move(result.gradient), input_size_, "objective gradient")};
}

ValueGradient Objective::do_value_and_grad(const Vector&, const ParameterView&) const {
    throw UnsupportedCapability("objective has no joint evaluation implementation");
}

}  // namespace physopt
