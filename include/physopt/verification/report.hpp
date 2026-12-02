#pragma once

#include "physopt/verification/options.hpp"

#include <map>

namespace physopt::verification {

enum class Status { Pass, Fail, Inconclusive, Skipped, NotApplicable, Error };
enum class Reason {
    None,
    UnsupportedCapability,
    InvalidConfiguration,
    InvalidDimension,
    NonFinite,
    NoFeasiblePerturbation,
    PrecisionLimited,
    EvaluationException,
    PossibleNonsmooth,
    PossibleNoise,
    NoStableRegion,
    BudgetExhausted,
    Mismatch,
    NearZero,
    Disabled,
    EmptyConstraints,
    CoverageLimit,
    RepeatabilityUnknown,
    OutsideDomain,
    NoReference
};
const char* name(Status value);
const char* name(Reason value);
const char* name(Check value);

struct Decision {
    Status status = Status::Inconclusive;
    Reason reason = Reason::None;
    std::string detail;
};

struct Comparison {
    double absolute, relative, maximum, actual_norm, reference_norm;
    bool matches, near_zero;
    std::optional<double> actual_scalar, reference_scalar, cosine;
};

// Throws invalid_argument for size/configuration errors and domain_error for
// non-finite or unrepresentable metrics. cosine is defined only for full vectors.
Comparison compare(const Vector& actual, const Vector& reference, Tolerance tolerance, double floor,
                   std::optional<double> component_atol = {}, bool full_cosine = false);

struct VectorSummary {
    Index size;
    std::uint64_t fingerprint;
    std::optional<double> norm;
    std::vector<double> values;
};
VectorSummary summarize(const Vector& value, std::size_t value_limit);

struct StepEvidence {
    double h = 0;
    std::string method = "none";
    Decision decision;
    std::optional<double> plus_norm, minus_norm, slope_gap;
    std::optional<Comparison> comparison;
    bool stable_region = false;
};

struct CheckResult {
    std::string component;
    Check kind;
    std::string direction, weight;
    bool required;
    Decision decision;
    std::optional<Comparison> comparison;
    std::vector<StepEvidence> steps;
};

struct Counts {
    CallLimits attempted{}, failed{};
};

struct Block {
    std::string name;
    Index offset, size;
    Shape shape;
};

struct Violation {
    std::string block;
    Index index;
    double value, excess;
};

struct ViolationSummary {
    double maximum = 0, l2 = 0, tolerance = 0;
    Index count = 0;
    std::vector<Violation> worst;
};

struct VerificationReport {
    std::string model_id, sample_id;
    Index input_size = 0, output_size = 0;
    std::optional<std::uint64_t> parameter_version;
    Settings settings;
    std::map<std::string, std::string> metadata;
    std::map<std::string, double> metrics;
    std::map<std::string, VectorSummary> vectors;
    std::vector<Block> variables, constraints;
    std::map<std::string, ViolationSummary> violations;
    std::vector<CheckResult> checks;
    Counts calls;
    std::map<std::string, Counts> calls_by_check;
    double elapsed_seconds = 0;

    // Summarizes required coverage. Any executed failure or error takes precedence.
    Status summary() const;
};

} // namespace physopt::verification
