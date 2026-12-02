#include "verification/model.hpp"

#include <algorithm>
#include <random>

namespace physopt::verification::internal {

ProbePlan plan_probes(const VerificationOptions& o, Index n, bool weights,
                      const std::vector<Block>& blocks) {
    const auto& settings = o.settings;
    const auto& user = weights ? o.weights : o.directions;
    const auto& axes = weights ? settings.output_axes : settings.input_axes;
    const auto limit = weights ? settings.max_weights : settings.max_directions;
    const auto random = weights ? settings.random_weights : settings.random_directions;
    ProbePlan plan;
    auto add_group = [&](std::size_t count, auto create) {
        const auto take = std::min(count, limit - plan.probes.size());
        for (std::size_t i = 0; i < take; ++i)
            plan.probes.push_back(create(i));
        plan.omitted += count - take;
    };
    add_group(user.size(),
              [&](std::size_t i) { return Probe{ProbeSource::User, i, 0, n, "user" + std::to_string(i)}; });
    add_group(axes.size(), [&](std::size_t i) {
        return Probe{ProbeSource::Axis, i, axes[i], 1, "axis" + std::to_string(axes[i])};
    });
    add_group(random, [&](std::size_t i) {
        return Probe{ProbeSource::Random, i, 0, n, "random" + std::to_string(i)};
    });
    if (settings.block_probes)
        add_group(blocks.size(), [&](std::size_t i) {
            return Probe{ProbeSource::Block, i, blocks[i].offset, blocks[i].size,
                         "block/" + blocks[i].name};
        });
    return plan;
}

Vector make_probe(Session& s, const std::string& component, const Probe& p, Index n, bool weight,
                  const Vector& x, const Bounds* bounds) {
    const auto& o = s.options;
    const std::string key = component + (weight ? "/w/" : "/v/") + p.label;
    Vector d;
    if (p.source == ProbeSource::User) {
        const auto& raw = (weight ? o.weights : o.directions).at(p.index);
        s.report.vectors[key + "/original"] = summarize(raw, o.settings.value_limit);
        d = actual_direction(raw, n, o.settings.normalize_user_directions);
    } else {
        if (p.start < 0 || p.start >= n || p.size > n - p.start)
            throw DimensionError("invalid coordinate probe " + p.label);
        d = Vector::Zero(n);
        if (p.source == ProbeSource::Axis)
            d[p.start] = 1;
        else {
            // A probe has its own stream, independent of skipped earlier checks.
            std::mt19937_64 gen(o.settings.seed + 0x9e3779b97f4a7c15ULL * (p.index + 1) +
                                (weight ? 0xd1b54a32d192ed03ULL : 0) +
                                (p.source == ProbeSource::Block ? 0x94d049bb133111ebULL : 0));
            for (Index i = p.start; i < p.start + p.size; ++i) {
                d[i] = 2 * std::ldexp(static_cast<double>(gen() >> 11), -53) - 1;
            }
        }
        if (!weight && bounds && o.settings.respect_bounds) {
            for (Index i = 0; i < n; ++i) {
                const bool lower = x[i] == bounds->lower()[i], upper = x[i] == bounds->upper()[i];
                if ((lower && upper) || (!o.settings.allow_one_sided && (lower || upper)))
                    d[i] = 0;
                else if (lower)
                    d[i] = std::abs(d[i]);
                else if (upper)
                    d[i] = -std::abs(d[i]);
            }
        }
        const double norm = d.stableNorm();
        if (norm == 0)
            stop(Status::Skipped, Reason::NoFeasiblePerturbation, "no free coordinates in " + p.label);
        d /= norm;
    }
    s.report.vectors[key] = summarize(d, o.settings.value_limit);
    return d;
}

} // namespace physopt::verification::internal
