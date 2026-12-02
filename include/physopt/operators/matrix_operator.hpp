#pragma once

#include "physopt/core/operator.hpp"

namespace physopt {

// Dense reference map A*x. Owns its finite m-by-n matrix.
class MatrixOperator final : public Operator {
public:
    explicit MatrixOperator(Matrix matrix);
    OperatorCapabilities capabilities() const noexcept override { return {true, true, true}; }

private:
    Vector do_forward(const Vector&, const ParameterView&) const override;
    Vector do_jvp(const Vector&, const ParameterView&, const Vector&) const override;
    Vector do_vjp(const Vector&, const ParameterView&, const Vector&) const override;
    Matrix matrix_;
};

}  // namespace physopt
