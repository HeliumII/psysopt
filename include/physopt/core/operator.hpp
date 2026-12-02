#pragma once

#include "physopt/core/errors.hpp"
#include "physopt/core/parameter.hpp"

namespace physopt {

struct OperatorCapabilities {
    bool jvp = false;
    bool vjp = false;
    bool linear = false;  // declared for fixed parameters
};

// F: R^n -> R^m, n,m > 0. Forward is required. Capabilities and dimensions
// stay fixed for the operator's lifetime. Inputs are borrowed for the call.
// Public methods validate dimensions and finite inputs (invalid_argument),
// reject non-finite results (domain_error), and propagate user exceptions.
class Operator {
public:
    virtual ~Operator() = default;
    Index input_size() const noexcept { return input_size_; }
    Index output_size() const noexcept { return output_size_; }
    virtual OperatorCapabilities capabilities() const noexcept { return {}; }

    Vector forward(const Vector& x, const ParameterView& p) const;
    // Missing derivative products throw UnsupportedCapability. Results own their data.
    Vector jvp(const Vector& x, const ParameterView& p, const Vector& v) const;  // n -> m
    Vector vjp(const Vector& x, const ParameterView& p, const Vector& w) const;  // m -> n

protected:
    Operator(Index input_size, Index output_size);
    virtual Vector do_forward(const Vector& x, const ParameterView& p) const = 0;
    virtual Vector do_jvp(const Vector& x, const ParameterView& p, const Vector& v) const;
    virtual Vector do_vjp(const Vector& x, const ParameterView& p, const Vector& w) const;

private:
    const Index input_size_;
    const Index output_size_;
};

}  // namespace physopt
