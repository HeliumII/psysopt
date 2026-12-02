#include "projector.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

namespace physopt::apps {
namespace {

// Cache the entry point and distances between grid planes for each ray.
// Both passes visit the same voxels on demand, with O(rays) geometry storage.
struct Ray {
    Index first = 0;
    double length = 0;
    std::array<double,3> next{}, interval{};
    std::array<Index,3> increment{}, cells_left{};
};

Ray clip_ray(const Eigen::Vector3d& source, const Eigen::Vector3d& detector,
             const std::array<Index,3>& dims, const Eigen::Vector3d& spacing) {
    const Eigen::Vector3d diff = detector - source;
    const double distance = diff.stableNorm();
    if (!(distance > 0) || !std::isfinite(distance))
        throw std::invalid_argument("CT ray endpoints must be distinct with finite separation");
    const Eigen::Vector3d dir = diff / distance;
    Eigen::Vector3d lower;
    double enter = 0, exit = distance;
    for (int a = 0; a < 3; ++a) {
        lower[a] = -0.5 * (dims[a] * spacing[a]);
        if (!std::isfinite(lower[a])) throw std::invalid_argument("nonfinite CT field of view");
        if (dir[a] == 0) {
            // Half-open voxel boundaries also define rays on an interior plane.
            if (source[a] < lower[a] || source[a] >= -lower[a]) return {};
        } else {
            const double t0 = (lower[a] - source[a]) / dir[a];
            const double t1 = (-lower[a] - source[a]) / dir[a];
            enter = std::max(enter, std::min(t0,t1));
            exit = std::min(exit, std::max(t0,t1));
        }
    }
    if (enter >= exit) return {};
    Ray ray;
    ray.length = exit - enter;
    const std::array<Index,3> strides{1, dims[0], dims[0] * dims[1]};
    for (int a = 0; a < 3; ++a) {
        const double coord = (std::fma(enter, dir[a], source[a]) - lower[a]) / spacing[a];
        const double cell = dir[a] < 0 ? std::ceil(coord) - 1 : std::floor(coord);
        const Index i = static_cast<Index>(std::clamp(cell, 0.0, static_cast<double>(dims[a] - 1)));
        ray.first += strides[a] * i;
        if (dir[a] == 0) {
            ray.next[a] = std::numeric_limits<double>::infinity();
            continue;
        }
        const bool positive = dir[a] > 0;
        const double face = lower[a] + (i + (positive ? 1 : 0)) * spacing[a];
        ray.next[a] = std::max(0.0, (face - source[a]) / dir[a] - enter);
        ray.interval[a] = spacing[a] / std::abs(dir[a]);
        ray.increment[a] = positive ? strides[a] : -strides[a];
        ray.cells_left[a] = positive ? dims[a] - i : i + 1;
    }
    return ray;
}

template <class Visit>
void traverse(const Ray& ray, Visit visit) {
    Index index = ray.first;
    auto next = ray.next;
    auto left = ray.cells_left;
    double start = 0;
    while (start < ray.length) {
        const double end = std::min({next[0], next[1], next[2], ray.length});
        if (end > start) visit(index, end - start);
        if (end == ray.length) break;
        for (int a = 0; a < 3; ++a) {
            if (next[a] == end) {
                if (--left[a] == 0) return;
                index += ray.increment[a];
                next[a] += ray.interval[a];
            }
        }
        start = end;
    }
}

class RayProjector final : public Operator {
public:
    RayProjector(const Shape& shape, const Eigen::Vector3d& spacing, const Matrix& sources, const Matrix& detectors)
        : Operator(shape_size(shape), sources.rows()) {
        if (shape.size() != 3 || !spacing.allFinite() || (spacing.array() <= 0).any())
            throw std::invalid_argument("CT requires three positive grid dimensions and a finite positive voxel pitch");
        if (sources.cols() != 3 || detectors.cols() != 3 || sources.rows() != detectors.rows()
            || !sources.allFinite() || !detectors.allFinite())
            throw std::invalid_argument("CT endpoints must have matching finite (rays,3) arrays");
        const std::array<Index,3> xyz{shape[2], shape[1], shape[0]};
        const Eigen::Vector3d xyz_spacing = spacing.reverse();
        rays_.reserve(sources.rows());
        for (Index i = 0; i < sources.rows(); ++i)
            rays_.push_back(clip_ray(sources.row(i).transpose(), detectors.row(i).transpose(), xyz, xyz_spacing));
    }
    OperatorCapabilities capabilities() const noexcept override { return {true, true, true}; }

private:
    Vector do_forward(const Vector& x, const ParameterView&) const override {
        Vector out = Vector::Zero(output_size());
        for (Index i = 0; i < output_size(); ++i)
            traverse(rays_[i], [&](Index j, double mm) { out[i] += mm * x[j]; });
        return out;
    }
    Vector do_jvp(const Vector&, const ParameterView& p, const Vector& v) const override {
        return do_forward(v,p);
    }
    Vector do_vjp(const Vector&, const ParameterView&, const Vector& w) const override {
        Vector out = Vector::Zero(input_size());
        for (Index i = 0; i < output_size(); ++i)
            traverse(rays_[i], [&](Index j, double mm) { out[j] += mm * w[i]; });
        return out;
    }
    std::vector<Ray> rays_;
};

} // namespace

std::shared_ptr<Operator> ct_projector(const Shape& shape, const Eigen::Vector3d& spacing,
                                      const Matrix& sources, const Matrix& detectors) {
    return std::make_shared<RayProjector>(shape,spacing,sources,detectors);
}

} // namespace physopt::apps
