#include "physopt/operators/matrix_operator.hpp"

#include <utility>

namespace physopt {

MatrixOperator::MatrixOperator(Matrix matrix)
    : Operator(matrix.cols(), matrix.rows()), matrix_(std::move(matrix)) {
    if (!matrix_.allFinite()) {
        throw std::invalid_argument("matrix must be finite");
    }
}

Vector MatrixOperator::do_forward(const Vector& x, const ParameterView&) const {
    return matrix_ * x;
}

Vector MatrixOperator::do_jvp(const Vector&, const ParameterView& p, const Vector& v) const {
    return do_forward(v, p);
}

Vector MatrixOperator::do_vjp(const Vector&, const ParameterView&, const Vector& w) const {
    return matrix_.transpose() * w;
}

}  // namespace physopt
