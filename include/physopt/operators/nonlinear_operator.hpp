#pragma once

#include "physopt/core/operator.hpp"

namespace physopt {

// Elementwise square, from R^n to R^n.
class NonlinearOperator final : public Operator {
public:
    explicit NonlinearOperator(Index size) : Operator(size, size) {}
    OperatorCapabilities capabilities() const noexcept override { return {true, true, false}; }

private:
    Vector do_forward(const Vector&, const ParameterView&) const override;
    Vector do_jvp(const Vector&, const ParameterView&, const Vector&) const override;
    Vector do_vjp(const Vector&, const ParameterView&, const Vector&) const override;
};

}  // namespace physopt
