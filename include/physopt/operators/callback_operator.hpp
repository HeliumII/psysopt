#pragma once

#include "physopt/core/operator.hpp"

#include <functional>

namespace physopt {

// Owns the callables. Referenced captures must outlive every evaluation.
// External model data must stay immutable during a call. Exceptions propagate.
// Concurrent use requires thread-safe callbacks and captures.
class CallbackOperator final : public Operator {
public:
    using Forward = std::function<Vector(const Vector&, const ParameterView&)>;
    using Product = std::function<Vector(const Vector&, const ParameterView&, const Vector&)>;

    CallbackOperator(Index input_size, Index output_size, Forward forward,
                     Product jvp = {}, Product vjp = {}, bool is_linear = false);
    OperatorCapabilities capabilities() const noexcept override;

private:
    Vector do_forward(const Vector&, const ParameterView&) const override;
    Vector do_jvp(const Vector&, const ParameterView&, const Vector&) const override;
    Vector do_vjp(const Vector&, const ParameterView&, const Vector&) const override;
    Forward forward_;
    Product jvp_;
    Product vjp_;
    bool linear_;
};

}  // namespace physopt
