#pragma once

#include "physopt/core/errors.hpp"
#include "physopt/core/parameter.hpp"

namespace physopt {

struct ValueGradient {
    double value;
    Vector gradient;
};

// Scalar f(x;p) at finite x of fixed, positive dimension. evaluate() and
// gradient() validate inputs and results with the same errors as Operator.
class Objective {
public:
    virtual ~Objective() = default;
    Index input_size() const noexcept { return input_size_; }
    virtual bool supports_gradient() const noexcept { return false; }
    // True when a single model invocation supplies both results.
    virtual bool supports_joint_evaluation() const noexcept { return false; }
    double evaluate(const Vector& x, const ParameterView& p) const;
    Vector gradient(const Vector& x, const ParameterView& p) const;
    ValueGradient value_and_grad(const Vector& x, const ParameterView& p) const;

protected:
    explicit Objective(Index input_size);
    virtual double do_evaluate(const Vector& x, const ParameterView& p) const = 0;
    virtual Vector do_gradient(const Vector& x, const ParameterView& p) const;
    virtual ValueGradient do_value_and_grad(const Vector& x, const ParameterView& p) const;

private:
    const Index input_size_;
};

}  // namespace physopt
