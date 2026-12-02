#include "physopt/graph/ops.hpp"
#include "physopt/graph/ports.hpp"
#include "physopt/operators/callback_operator.hpp"
#include "physopt/operators/nonlinear_operator.hpp"
#include <cmath>
#include <functional>
#include <stdexcept>

namespace physopt::graph::ops {
namespace {
class PackedOp final : public Operator, public PortLayout {
  public:
    PackedOp(Op op, std::vector<Index> sizes)
        : Operator(op->input_size(), op->output_size()), op_(std::move(op)), sizes_(std::move(sizes)) {}
    const std::vector<Index> &port_sizes() const noexcept override { return sizes_; }
    OperatorCapabilities capabilities() const noexcept override { return op_->capabilities(); }

  private:
    Vector do_forward(const Vector &x, const ParameterView &p) const override { return op_->forward(x, p); }
    Vector do_jvp(const Vector &x, const ParameterView &p, const Vector &v) const override {
        return op_->jvp(x, p, v);
    }
    Vector do_vjp(const Vector &x, const ParameterView &p, const Vector &w) const override {
        return op_->vjp(x, p, w);
    }
    Op op_;
    std::vector<Index> sizes_;
};
Op ports(Op op, std::vector<Index> sizes) {
    return std::make_shared<PackedOp>(std::move(op), std::move(sizes));
}
Index total_size(const std::vector<Index> &sizes) {
    if (sizes.empty())
        throw std::invalid_argument("empty port list");
    Index total = 0;
    for (const Index size : sizes) {
        if (size <= 0)
            throw std::invalid_argument("invalid port size");
        total = checked_size_sum(total, size);
    }
    return total;
}
using Map = std::function<Vector(const Vector &)>;
Op linear(std::vector<Index> sizes, Index m, Map forward, Map transpose) {
    const Index n = total_size(sizes);
    auto op = std::make_shared<CallbackOperator>(
        n, m, [forward](const Vector &x, const ParameterView &) { return forward(x); },
        [forward](const Vector &, const ParameterView &, const Vector &v) { return forward(v); },
        [transpose](const Vector &, const ParameterView &, const Vector &w) { return transpose(w); }, true);
    return ports(std::move(op), std::move(sizes));
}
Op combine(Index n, double sign) {
    return linear(
        {n, n}, n, [=](const Vector &x) -> Vector { return x.head(n) + sign * x.tail(n); },
        [=](const Vector &w) -> Vector {
            Vector d(2 * n);
            d << w, sign * w;
            return d;
        });
}
using ScalarValue = std::function<double(const Vector &)>;
Op scalar_energy(Index n, ScalarValue value, Map gradient) {
    auto op = std::make_shared<CallbackOperator>(
        n, 1,
        [value](const Vector &x, const ParameterView &) -> Vector { return Vector::Constant(1, value(x)); },
        [gradient](const Vector &x, const ParameterView &, const Vector &v) -> Vector {
            return Vector::Constant(1, gradient(x).dot(v));
        },
        [gradient](const Vector &x, const ParameterView &, const Vector &w) -> Vector {
            return w[0] * gradient(x);
        });
    return ports(std::move(op), {n});
}
} // namespace

Op add(Index n) { return combine(n, 1); }
Op subtract(Index n) { return combine(n, -1); }
Op multiply(Index n) {
    auto op = std::make_shared<CallbackOperator>(
        total_size({n, n}), n,
        [=](const Vector &x, const ParameterView &) -> Vector { return x.head(n).cwiseProduct(x.tail(n)); },
        [=](const Vector &x, const ParameterView &, const Vector &v) -> Vector {
            return x.head(n).cwiseProduct(v.tail(n)) + x.tail(n).cwiseProduct(v.head(n));
        },
        [=](const Vector &x, const ParameterView &, const Vector &w) -> Vector {
            Vector d(2 * n);
            d << w.cwiseProduct(x.tail(n)), w.cwiseProduct(x.head(n));
            return d;
        });
    return ports(std::move(op), {n, n});
}
Op scale(Index n, double factor) {
    if (!std::isfinite(factor))
        throw std::invalid_argument("non-finite scale");
    auto map = [=](const Vector &v) -> Vector { return factor * v; };
    return linear({n}, n, map, map);
}
Op square(Index n) { return ports(std::make_shared<NonlinearOperator>(n), {n}); }
Op sum(Index n) {
    return linear(
        {n}, 1, [](const Vector &v) -> Vector { return Vector::Constant(1, v.sum()); },
        [=](const Vector &w) -> Vector { return Vector::Constant(n, w[0]); });
}
Op squared_l2(Index n) {
    return scalar_energy(
        n, [](const Vector &x) { return x.squaredNorm(); },
        [](const Vector &x) -> Vector { return 2 * x; });
}
Op squared_hinge(Index n) {
    return scalar_energy(
        n, [](const Vector &x) { return x.cwiseMax(0).squaredNorm(); },
        [](const Vector &x) -> Vector { return 2 * x.cwiseMax(0); });
}
Op smoothness(Index n) {
    return scalar_energy(
        n, [=](const Vector &x) { return (x.tail(n - 1) - x.head(n - 1)).squaredNorm(); },
        [=](const Vector &x) -> Vector {
            const Vector d = 2 * (x.tail(n - 1) - x.head(n - 1));
            Vector g = Vector::Zero(n);
            g.head(n - 1) -= d;
            g.tail(n - 1) += d;
            return g;
        });
}
Op slice(Index n, Index begin, Index count) {
    if (begin < 0 || begin >= n || count <= 0 || count > n - begin)
        throw std::invalid_argument("invalid slice range");
    return linear(
        {n}, count, [=](const Vector &x) -> Vector { return x.segment(begin, count); },
        [=](const Vector &w) -> Vector {
            Vector d = Vector::Zero(n);
            d.segment(begin, count) = w;
            return d;
        });
}
Op gather(Index n, std::vector<Index> indices) {
    if (indices.empty())
        throw std::invalid_argument("empty gather");
    for (Index i : indices)
        if (i < 0 || i >= n)
            throw std::out_of_range("invalid gather index");
    const auto count = static_cast<Index>(indices.size());
    return linear(
        {n}, count,
        [=](const Vector &x) -> Vector {
            Vector y(count);
            for (Index i = 0; i < count; ++i)
                y[i] = x[indices[i]];
            return y;
        },
        [=](const Vector &w) -> Vector {
            Vector d = Vector::Zero(n);
            for (Index i = 0; i < count; ++i)
                d[indices[i]] += w[i];
            return d;
        });
}
Op concat(const std::vector<Index> &sizes) {
    const Index n = total_size(sizes);
    auto identity = [](const Vector &v) -> Vector { return v; };
    return linear(sizes, n, identity, identity);
}
} // namespace physopt::graph::ops
