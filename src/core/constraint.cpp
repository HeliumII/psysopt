#include "physopt/core/constraint.hpp"
#include "core/validation.hpp"

#include <utility>

namespace physopt {

Constraint::Constraint(std::shared_ptr<const Operator> model, Bounds bounds)
    : model_(std::move(model)), bounds_(std::move(bounds)) {
    if (!model_) {
        throw std::invalid_argument("constraint requires an operator");
    }
    detail::require_size(bounds_.size(), output_size(), "constraint bounds");
}

Vector Constraint::evaluate(const Vector& x, const ParameterView& p) const {
    return model_->forward(x, p);
}

Vector Constraint::jvp(const Vector& x, const ParameterView& p, const Vector& v) const {
    return model_->jvp(x, p, v);
}

Vector Constraint::vjp(const Vector& x, const ParameterView& p, const Vector& w) const {
    return model_->vjp(x, p, w);
}

}  // namespace physopt
