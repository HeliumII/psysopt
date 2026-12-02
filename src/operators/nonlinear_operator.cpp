#include "physopt/operators/nonlinear_operator.hpp"

namespace physopt {

Vector NonlinearOperator::do_forward(const Vector& x, const ParameterView&) const {
    return x.array().square();
}

Vector NonlinearOperator::do_jvp(const Vector& x, const ParameterView&, const Vector& v) const {
    return 2.0 * x.cwiseProduct(v);
}

Vector NonlinearOperator::do_vjp(const Vector& x, const ParameterView& p, const Vector& w) const {
    return do_jvp(x, p, w);  // diagonal real Jacobian
}

}  // namespace physopt
