#pragma once

#include "physopt/core/types.hpp"
#include "physopt/core/errors.hpp"

#include <stdexcept>
#include <string>

namespace physopt::detail {

inline void require_name(const std::string& name) {
    if (name.empty() || name.front() == ' ' || name.back() == ' ') {
        throw std::invalid_argument("name must be nonempty and have no outer spaces");
    }
    for (unsigned char ch : name) {
        if (ch < 32 || ch == 127) {
            throw std::invalid_argument("name contains a control character");
        }
    }
}

inline void require_size(Index actual, Index expected, const char* label) {
    if (actual != expected) {
        throw DimensionError(std::string(label) + " has size " + std::to_string(actual)
                                    + ", expected " + std::to_string(expected));
    }
}

inline void require_input(const Vector& value, Index expected, const char* label) {
    require_size(value.size(), expected, label);
    if (!value.allFinite()) {
        throw std::invalid_argument(std::string(label) + " must be finite");
    }
}

inline Vector checked_result(Vector value, Index expected, const char* label) {
    require_size(value.size(), expected, label);
    if (!value.allFinite()) {
        throw NonFiniteResult(std::string(label) + " contains a non-finite result");
    }
    return value;
}

}  // namespace physopt::detail
