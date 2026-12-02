#include "physopt/operators/callback_operator.hpp"

#include <utility>

namespace physopt {

CallbackOperator::CallbackOperator(Index input_size, Index output_size, Forward forward,
                                   Product jvp, Product vjp, bool is_linear)
    : Operator(input_size, output_size), forward_(std::move(forward)),
      jvp_(std::move(jvp)), vjp_(std::move(vjp)), linear_(is_linear) {
    if (!forward_) {
        throw std::invalid_argument("forward callback is required");
    }
}

OperatorCapabilities CallbackOperator::capabilities() const noexcept {
    return {static_cast<bool>(jvp_), static_cast<bool>(vjp_), linear_};
}

Vector CallbackOperator::do_forward(const Vector& x, const ParameterView& p) const {
    return forward_(x, p);
}

Vector CallbackOperator::do_jvp(const Vector& x, const ParameterView& p, const Vector& v) const {
    return jvp_(x, p, v);
}

Vector CallbackOperator::do_vjp(const Vector& x, const ParameterView& p, const Vector& w) const {
    return vjp_(x, p, w);
}

}  // namespace physopt
