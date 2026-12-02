#pragma once

#include "verification/runtime.hpp"

namespace physopt::verification::internal {

struct Model {
    std::string component;
    Index input, output;
    ForwardFunction forward;
    // Products are bound to the verification point and fixed parameter view.
    std::function<Vector(const Vector&)> jvp, vjp;
    bool linear = false;
    bool objective = false;
    std::function<Vector()> gradient;
};

enum class ProbeSource { User, Axis, Random, Block };
struct Probe {
    ProbeSource source;
    std::size_t index;
    Index start, size;
    std::string label;
};
struct ProbePlan {
    std::vector<Probe> probes;
    std::size_t omitted = 0;
};

ProbePlan plan_probes(const VerificationOptions& o, Index size, bool weights,
                      const std::vector<Block>& blocks);
Vector make_probe(Session& s, const std::string& component, const Probe& probe, Index size, bool weight,
                  const Vector& x, const Bounds* bounds);
std::optional<Vector> verify_model(Session& s, const Model& model, const Vector& x, const Bounds* bounds,
                                   const Vector* forward_reference);

void measure_bounds(Session& s, const std::string& component, Check check, const Vector& value,
                    const Bounds& bounds, const std::vector<Block>& blocks);

CheckResult& record(Session& s, const std::string& component, Check check, bool required, Decision decision,
                    std::string direction = {}, std::string weight = {});

} // namespace physopt::verification::internal
