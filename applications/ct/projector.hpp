#pragma once

#include "physopt/core/operator.hpp"
#include <memory>

namespace physopt::apps {

// Volumes are flattened in (z,y,x) order. Each row of the endpoint matrices
// defines one finite source-to-detector segment in world (x,y,z) millimetres.
std::shared_ptr<Operator> ct_projector(const Shape& shape_zyx, const Eigen::Vector3d& spacing_zyx,
                                      const Matrix& sources_xyz, const Matrix& detectors_xyz);

} // namespace physopt::apps
