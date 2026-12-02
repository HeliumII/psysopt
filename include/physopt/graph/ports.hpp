#pragma once
#include "physopt/core/types.hpp"

namespace physopt::graph {
class PortLayout {
  public:
    virtual ~PortLayout() = default;
    virtual const std::vector<Index> &port_sizes() const noexcept = 0;
};
} // namespace physopt::graph
