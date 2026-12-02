#pragma once

#include <Eigen/Core>
#include <vector>

namespace physopt {

using Index = Eigen::Index;
using Vector = Eigen::VectorXd;
using Matrix = Eigen::MatrixXd;
using Shape = std::vector<Index>;

// A shape has at least one positive extent. Invalid shapes throw invalid_argument,
// and an unrepresentable product throws overflow_error before multiplication.
Index shape_size(const Shape& shape);

// Adds two nonnegative dimensions, throwing overflow_error if they do not fit.
Index checked_size_sum(Index left, Index right);

}  // namespace physopt
