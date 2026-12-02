#include "physopt/core/types.hpp"

#include <limits>
#include <stdexcept>

namespace physopt {

Index shape_size(const Shape& shape) {
    if (shape.empty()) {
        throw std::invalid_argument("shape must contain at least one extent");
    }
    Index count = 1;
    for (Index extent : shape) {
        if (extent <= 0) {
            throw std::invalid_argument("shape extents must be positive");
        }
        if (count > std::numeric_limits<Index>::max() / extent) {
            throw std::overflow_error("shape product exceeds Index");
        }
        count *= extent;
    }
    return count;
}

Index checked_size_sum(Index left, Index right) {
    if (left < 0 || right < 0) {
        throw std::invalid_argument("dimensions must be nonnegative");
    }
    if (right > std::numeric_limits<Index>::max() - left) {
        throw std::overflow_error("total dimension exceeds Index");
    }
    return left + right;
}

}  // namespace physopt
