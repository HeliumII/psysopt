#include "physopt/verification/report_writer.hpp"

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <limits>
#include <locale>
#include <sstream>
#include <stdexcept>

namespace physopt::verification {
namespace {

std::string number(double x) {
    if (std::isnan(x))
        return "nan";
    if (std::isinf(x))
        return x > 0 ? "+inf" : "-inf";
    std::ostringstream out;
    out.imbue(std::locale::classic());
    out << std::setprecision(std::numeric_limits<double>::max_digits10) << x;
    return out.str();
}
std::string number(const std::optional<double>& x) {
    return x ? number(*x) : "";
}
std::string flag(bool v) {
    return v ? "true" : "false";
}

template <class Range, class Format> std::string join(const Range& values, Format format) {
    std::string result;
    for (const auto& v : values) {
        if (!result.empty())
            result += ' ';
        result += format(v);
    }
    return result;
}
struct Field {
    std::string section, key, value;
};

std::vector<Field> fields(const VerificationReport& r) {
    const auto& s = r.settings;
    std::vector<Field> f;
    auto put = [&](std::string area, std::string key, std::string val) {
        f.push_back({std::move(area), std::move(key), std::move(val)});
    };
    auto integers = [](const auto& v) { return join(v, [](auto n) { return std::to_string(n); }); };
    auto doubles = [](const auto& v) { return join(v, [](double x) { return number(x); }); };
    auto checks = [](const auto& v) { return join(v, [](Check k) { return name(k); }); };
    put("report", "schema", "physopt.verification.v1");
    put("report", "model", r.model_id);
    put("report", "sample", r.sample_id);
    put("report", "required_summary", name(r.summary()));
    put("report", "input_size", std::to_string(r.input_size));
    put("report", "output_size", std::to_string(r.output_size));
    put("report", "parameter_version", r.parameter_version ? std::to_string(*r.parameter_version) : "");
    put("report", "elapsed_seconds", number(r.elapsed_seconds));
    for (const auto& kv : r.metadata)
        put("metadata", kv.first, kv.second);
    for (const auto& kv : r.metrics)
        put("metric", kv.first, number(kv.second));
    put("settings", "seed", std::to_string(s.seed));
    put("settings", "generator", "mt19937_64, uniform signed 53-bit samples, unit 2-norm");
    put("settings", "directions_random/max",
        std::to_string(s.random_directions) + "/" + std::to_string(s.max_directions));
    put("settings", "weights_random/max",
        std::to_string(s.random_weights) + "/" + std::to_string(s.max_weights));
    put("settings", "input_axes", integers(s.input_axes));
    put("settings", "output_axes", integers(s.output_axes));
    put("settings", "block_probes", flag(s.block_probes));
    put("settings", "normalize_user_directions", flag(s.normalize_user_directions));
    put("settings", "steps", doubles(s.steps));
    put("settings", "h_rule", s.absolute_steps ? "actual h" : "alpha * max(1,norm(x)) / norm(v)");
    put("settings", "stable_steps", std::to_string(s.stable_steps));
    put("settings", "selection",
        "longest contiguous stable same-stencil window from Forward; first window wins ties");
    put("settings", "respect_bounds", flag(s.respect_bounds));
    put("settings", "allow_one_sided", flag(s.allow_one_sided));
    put("settings", "repeats", std::to_string(s.repeats));
    put("settings", "scale_floor", number(s.scale_floor));
    put("settings", "perturbation_rtol", number(s.perturbation_rtol));
    put("settings", "feasibility_atol", number(s.feasibility_atol));
    put("settings", "component_atol", number(s.component_atol));
    put("settings", "small_vector_value_limit", std::to_string(std::min<std::size_t>(64, s.value_limit)));
    put("settings", "required", checks(s.required));
    put("settings", "disabled", checks(s.disabled));
    auto tol = [&](const char* key, Tolerance t) {
        put("tolerance", key, number(t.absolute) + " " + number(t.relative));
    };
    tol("analytic", s.analytic);
    tol("central", s.difference);
    tol("one_sided", s.one_sided);
    tol("stability", s.stability);
    tol("slope_gap", s.slope_gap);
    tol("repeatability", s.repeatability);
    put("budget", "global F G J V", integers(s.global_budget));
    put("budget", "per_check F G J V", integers(s.check_budget));
    auto counts = [&](const std::string& scope, const Counts& c) {
        put("calls", scope + ".attempted F G J V", integers(c.attempted));
        put("calls", scope + ".failed F G J V", integers(c.failed));
    };
    counts("total", r.calls);
    for (const auto& kv : r.calls_by_check)
        counts(kv.first, kv.second);
    auto blocks = [&](const std::string& area, const std::vector<Block>& entries) {
        for (const auto& b : entries)
            put(area, b.name,
                std::to_string(b.offset) + " / " + std::to_string(b.size) + " / " + integers(b.shape));
    };
    blocks("variable offset/length/shape", r.variables);
    blocks("constraint offset/length/shape", r.constraints);
    for (const auto& kv : r.vectors) {
        const auto& v = kv.second;
        put("vector", kv.first + ".size", std::to_string(v.size));
        put("vector", kv.first + ".norm", number(v.norm));
        put("vector", kv.first + ".fnv1a64", std::to_string(v.fingerprint));
        if (!v.values.empty())
            put("vector", kv.first + ".values", doubles(v.values));
    }
    for (const auto& kv : r.violations) {
        const auto& v = kv.second;
        put("violation", kv.first + ".maximum", number(v.maximum));
        put("violation", kv.first + ".l2", number(v.l2));
        put("violation", kv.first + ".tolerance", number(v.tolerance));
        put("violation", kv.first + ".count", std::to_string(v.count));
        for (const auto& row : v.worst)
            put("violation", kv.first + "/" + row.block + "[" + std::to_string(row.index) + "]",
                number(row.excess));
    }
    return f;
}

std::string md(const std::string& value) {
    std::string out;
    for (char ch : value) {
        switch (ch) {
        case '|':
            out += "&#124;";
            break;
        case '<':
            out += "&lt;";
            break;
        case '>':
            out += "&gt;";
            break;
        case '&':
            out += "&amp;";
            break;
        case '\n':
            out += "<br>";
            break;
        case '\r':
            break;
        default:
            out += ch;
        }
    }
    return out;
}

void csv_line(std::ostream& out, const std::vector<std::string>& row) {
    bool first = true;
    for (const auto& field : row) {
        if (!first)
            out << ',';
        first = false;
        if (field.find_first_of(",\"\r\n") == std::string::npos) {
            out << field;
            continue;
        }
        out << '"';
        for (char ch : field) {
            if (ch == '"')
                out << '"';
            out << ch;
        }
        out << '"';
    }
    out << '\n';
}

const std::vector<std::string> columns = {
    "record",      "component",      "check",  "direction", "weight",    "index",     "status",
    "reason",      "required",       "detail", "method",    "h",         "plus_norm", "minus_norm",
    "slope_gap",   "stable",         "actual", "reference", "abs_error", "rel_error", "max_error",
    "actual_norm", "reference_norm", "cosine", "near_zero", "key",       "value"};

void csv_check(std::ostream& out, const CheckResult& c, const StepEvidence* step, std::size_t i) {
    const auto& verdict = step ? step->decision : c.decision;
    std::vector<std::string> row(columns.size());
    row[0] = step ? "step" : "check";
    row[1] = c.component;
    row[2] = name(c.kind);
    row[3] = c.direction;
    row[4] = c.weight;
    row[5] = step ? std::to_string(i) : "";
    row[6] = name(verdict.status);
    row[7] = name(verdict.reason);
    row[8] = flag(c.required);
    row[9] = verdict.detail;
    if (step) {
        row[10] = step->method;
        row[11] = number(step->h);
        row[12] = number(step->plus_norm);
        row[13] = number(step->minus_norm);
        row[14] = number(step->slope_gap);
        row[15] = flag(step->stable_region);
    }
    const auto& metric = step ? step->comparison : c.comparison;
    if (metric) {
        row[16] = number(metric->actual_scalar);
        row[17] = number(metric->reference_scalar);
        row[18] = number(metric->absolute);
        row[19] = number(metric->relative);
        row[20] = number(metric->maximum);
        row[21] = number(metric->actual_norm);
        row[22] = number(metric->reference_norm);
        row[23] = number(metric->cosine);
        row[24] = flag(metric->near_zero);
    }
    csv_line(out, row);
}
} // namespace

void write_csv(const VerificationReport& r, std::ostream& out) {
    csv_line(out, columns);
    for (const auto& field : fields(r)) {
        std::vector<std::string> row(columns.size());
        row[0] = "field";
        row[1] = field.section;
        row[25] = field.key;
        row[26] = field.value;
        csv_line(out, row);
    }
    for (const auto& c : r.checks) {
        csv_check(out, c, nullptr, 0);
        for (std::size_t i = 0; i < c.steps.size(); ++i)
            csv_check(out, c, &c.steps[i], i);
    }
    if (!out)
        throw std::runtime_error("CSV write failed");
}

void write_markdown(const VerificationReport& r, std::ostream& out) {
    out << "# " << md(r.model_id) << "\n\nRequired checks **" << name(r.summary()) << "**\n\n";
    out << "| Component | Check | Direction | Weight | Required | Status | Reason | Detail |\n"
           "|---|---|---|---|---|---|---|---|\n";
    for (const auto& c : r.checks) {
        out << "| " << md(c.component) << " | " << name(c.kind) << " | " << md(c.direction) << " | "
            << md(c.weight) << " | " << flag(c.required) << " | " << name(c.decision.status) << " | "
            << name(c.decision.reason) << " | " << md(c.decision.detail) << " |\n";
    }
    out << "\n## Numerical evidence\n\n| Check / probes | Method | h | Stable | Status / reason | Actual | "
           "Reference | Absolute error | Relative error | Max component | Slope gap | Norms (actual / reference) | "
           "Full gradient cosine | Realized perturbation norms (+ / -) |\n"
           "|---|---|---:|---|---|---:|---:|---:|---:|---:|---:|---|---:|---|\n";
    for (const auto& c : r.checks) {
        auto print = [&](const StepEvidence* e, const std::optional<Comparison>& metric) {
            const auto& d = e ? e->decision : c.decision;
            out << "| " << md(c.component) + "." + name(c.kind) << " " << md(c.direction) << " "
                << md(c.weight) << " | " << (e ? e->method : "") << " | " << (e ? number(e->h) : "")
                << " | " << (e ? flag(e->stable_region) : "") << " | " << name(d.status) << " / "
                << name(d.reason) << " | " << (metric ? number(metric->actual_scalar) : "") << " | "
                << (metric ? number(metric->reference_scalar) : "") << " | "
                << (metric ? number(metric->absolute) : "") << " | "
                << (metric ? number(metric->relative) : "") << " | "
                << (metric ? number(metric->maximum) : "") << " | " << (e ? number(e->slope_gap) : "")
                << " | " << (metric ? number(metric->actual_norm) + " / " + number(metric->reference_norm) : "")
                << " | " << (metric ? number(metric->cosine) : "") << " | "
                << (e ? number(e->plus_norm) + " / " + number(e->minus_norm) : "") << " |\n";
        };
        if (c.comparison)
            print(nullptr, c.comparison);
        for (const auto& e : c.steps)
            print(&e, e.comparison);
    }
    out << "\n## Configuration and coverage\n\n| Section | Field | Value |\n|---|---|---|\n";
    for (const auto& f : fields(r))
        out << "| " << md(f.section) << " | " << md(f.key) << " | " << md(f.value) << " |\n";
    if (!out)
        throw std::runtime_error("Markdown write failed");
}

} // namespace physopt::verification
