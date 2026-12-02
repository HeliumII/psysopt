#include "physopt/core/operator.hpp"
#include "core/validation.hpp"

namespace physopt {

Operator::Operator(Index input_size, Index output_size)
    : input_size_(input_size), output_size_(output_size) {
    if (input_size <= 0 || output_size <= 0) {
        throw std::invalid_argument("operator input and output sizes must be positive");
    }
}

Vector Operator::forward(const Vector& x, const ParameterView& p) const {
    detail::require_input(x, input_size_, "operator input");
    return detail::checked_result(do_forward(x, p), output_size_, "forward result");
}

Vector Operator::jvp(const Vector& x, const ParameterView& p, const Vector& v) const {
    detail::require_input(x, input_size_, "operator input");
    detail::require_input(v, input_size_, "JVP direction");
    if (!capabilities().jvp) {
        throw UnsupportedCapability("operator has no JVP");
    }
    return detail::checked_result(do_jvp(x, p, v), output_size_, "JVP result");
}

Vector Operator::vjp(const Vector& x, const ParameterView& p, const Vector& w) const {
    detail::require_input(x, input_size_, "operator input");
    detail::require_input(w, output_size_, "VJP weights");
    if (!capabilities().vjp) {
        throw UnsupportedCapability("operator has no VJP");
    }
    return detail::checked_result(do_vjp(x, p, w), input_size_, "VJP result");
}

Vector Operator::do_jvp(const Vector&, const ParameterView&, const Vector&) const {
    throw UnsupportedCapability("operator has no JVP implementation");
}

Vector Operator::do_vjp(const Vector&, const ParameterView&, const Vector&) const {
    throw UnsupportedCapability("operator has no VJP implementation");
}

}  // namespace physopt
