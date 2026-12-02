#include "physopt/operators/convolution_operator.hpp"

#include <algorithm>
#include <utility>

namespace physopt {

ConvolutionOperator::ConvolutionOperator(Index signal_size, Vector kernel)
    : Operator(signal_size, signal_size), kernel_(std::move(kernel)) {
    if (kernel_.size() == 0 || !kernel_.allFinite()) {
        throw std::invalid_argument("kernel must be nonempty and finite");
    }
}

Vector ConvolutionOperator::apply_kernel(const Vector& signal, bool transpose) const {
    Vector result = Vector::Zero(signal.size());
    const Index anchor = kernel_.size() / 2;
    for (Index j = 0; j < kernel_.size(); ++j) {
        const Index shift = anchor - j;
        Index source = std::max<Index>(0, shift);
        Index destination = std::max<Index>(0, -shift);
        const Index count = signal.size() - std::max(source, destination);
        if (count <= 0) {
            continue;
        }
        // Each tap maps one contiguous input interval to an output interval.
        // Its transpose sends weights back along exactly the same pairs.
        if (transpose) {
            std::swap(source, destination);
        }
        result.segment(destination, count) += kernel_[j] * signal.segment(source, count);
    }
    return result;
}

Vector ConvolutionOperator::do_forward(const Vector& x, const ParameterView&) const {
    return apply_kernel(x, false);
}

Vector ConvolutionOperator::do_jvp(const Vector&, const ParameterView&, const Vector& v) const {
    return apply_kernel(v, false);
}

Vector ConvolutionOperator::do_vjp(const Vector&, const ParameterView&, const Vector& w) const {
    return apply_kernel(w, true);
}

}  // namespace physopt
