#include "physopt/core/bounds.hpp"
#include "core/validation.hpp"

#include <limits>
#include <utility>

namespace physopt {

Bounds::Bounds(Vector lower, Vector upper)
    : lower_(std::move(lower)), upper_(std::move(upper)) {
    detail::require_size(upper_.size(), lower_.size(), "upper bound");
    const double inf = std::numeric_limits<double>::infinity();
    for (Index i = 0; i < size(); ++i) {
        if (!(lower_[i] <= upper_[i]) || lower_[i] == inf || upper_[i] == -inf) {
            throw std::invalid_argument("invalid bound interval at index " + std::to_string(i));
        }
    }
}

Bounds Bounds::unbounded(Index size) {
    if (size < 0) {
        throw std::invalid_argument("bound size must be nonnegative");
    }
    const double inf = std::numeric_limits<double>::infinity();
    return {Vector::Constant(size, -inf), Vector::Constant(size, inf)};
}

bool Bounds::has_finite_bound() const {
    return lower_.array().isFinite().any() || upper_.array().isFinite().any();
}

}  // namespace physopt
