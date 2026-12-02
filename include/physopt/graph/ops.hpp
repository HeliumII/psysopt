#pragma once
#include "physopt/core/operator.hpp"
#include <memory>
#include <vector>

namespace physopt::graph::ops {
using Op = std::shared_ptr<const Operator>;

// Binary operands have length n each and occupy consecutive input segments.
Op add(Index n);
Op subtract(Index n);
Op multiply(Index n);
Op scale(Index n, double factor);
Op square(Index n);
Op sum(Index n);
Op squared_l2(Index n);    // sum of squares
Op squared_hinge(Index n); // sum of max(x_i, 0)^2
Op smoothness(Index n);    // sum of squared successive differences
Op slice(Index n, Index begin, Index count);
Op gather(Index n, std::vector<Index> indices);
Op concat(const std::vector<Index> &port_sizes);
} // namespace physopt::graph::ops
