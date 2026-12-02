#pragma once

#include <stdexcept>

namespace physopt {

class DimensionError : public std::invalid_argument {
public:
    using std::invalid_argument::invalid_argument;
};

class NonFiniteResult : public std::domain_error {
public:
    using std::domain_error::domain_error;
};

class UnsupportedCapability : public std::logic_error {
public:
    using std::logic_error::logic_error;
};

}  // namespace physopt
