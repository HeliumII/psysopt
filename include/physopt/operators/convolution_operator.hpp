#pragma once

#include "physopt/core/operator.hpp"

namespace physopt {

// Same-size zero-padded 1D convolution: y[i] = sum_j k[j]*x[i+floor(K/2)-j].
// The kernel is owned and may be longer than the signal.
class ConvolutionOperator final : public Operator {
public:
    ConvolutionOperator(Index signal_size, Vector kernel);
    OperatorCapabilities capabilities() const noexcept override { return {true, true, true}; }

private:
    Vector apply_kernel(const Vector& signal, bool transpose) const;
    Vector do_forward(const Vector&, const ParameterView&) const override;
    Vector do_jvp(const Vector&, const ParameterView&, const Vector&) const override;
    Vector do_vjp(const Vector&, const ParameterView&, const Vector&) const override;
    Vector kernel_;
};

}  // namespace physopt
