#pragma once
#include "physopt/core/operator.hpp"

namespace physopt::example {

// s[0]=1, s[k+1]=0.5*s[k]+u[k]^2. Output the post-step states.
class TrajectoryOperator final : public Operator {
public:
    explicit TrajectoryOperator(Index horizon) : Operator(horizon, horizon) {}
    OperatorCapabilities capabilities() const noexcept override {
        return {true, true, false};
    }

private:
    Vector do_forward(const Vector& u, const ParameterView&) const override {
        Vector y(u.size());
        double state = 1;
        for (Index k = 0; k < u.size(); ++k) {
            state = 0.5 * state + u[k] * u[k];
            y[k] = state;
        }
        return y;
    }
    Vector do_jvp(const Vector& u, const ParameterView&, const Vector& v) const override {
        Vector y(u.size());
        double tangent = 0;
        for (Index k = 0; k < u.size(); ++k) {
            tangent = 0.5 * tangent + 2 * u[k] * v[k];
            y[k] = tangent;
        }
        return y;
    }
    Vector do_vjp(const Vector& u, const ParameterView&, const Vector& w) const override {
        Vector gradient(u.size());
        double adjoint = 0;
        for (Index k = u.size(); k-- > 0;) {
            adjoint = w[k] + 0.5 * adjoint;
            gradient[k] = 2 * u[k] * adjoint;
        }
        return gradient;
    }
};
} // namespace physopt::example
