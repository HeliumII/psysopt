#pragma once

#include "physopt/core/bounds.hpp"
#include "physopt/core/operator.hpp"

#include <memory>

namespace physopt {

// Hard vector constraint lower <= F(x;p) <= upper. The model is shared,
// bounds are owned, and all values/products follow the Operator contract.
class Constraint {
public:
    Constraint(std::shared_ptr<const Operator> model, Bounds bounds);
    Index input_size() const noexcept { return model_->input_size(); }
    Index output_size() const noexcept { return model_->output_size(); }
    OperatorCapabilities capabilities() const noexcept { return model_->capabilities(); }
    const Bounds& bounds() const noexcept { return bounds_; }

    Vector evaluate(const Vector& x, const ParameterView& p) const;
    Vector jvp(const Vector& x, const ParameterView& p, const Vector& v) const;
    Vector vjp(const Vector& x, const ParameterView& p, const Vector& w) const;

private:
    std::shared_ptr<const Operator> model_;
    Bounds bounds_;
};

}  // namespace physopt
