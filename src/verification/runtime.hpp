#pragma once

#include "physopt/core/errors.hpp"
#include "physopt/verification/finite_difference.hpp"

#include <chrono>
#include <cmath>
#include <exception>
#include <utility>

namespace physopt::verification::internal {

struct Issue {
    Decision decision;
};
[[noreturn]] inline void stop(Status s, Reason r, std::string message) {
    throw Issue{{s, r, std::move(message)}};
}

template <class Work> Decision guarded(Work work) {
    try {
        work();
    } catch (const Issue& e) {
        return e.decision;
    } catch (const DimensionError& e) {
        return {Status::Error, Reason::InvalidDimension, e.what()};
    } catch (const NonFiniteResult& e) {
        return {Status::Error, Reason::NonFinite, e.what()};
    } catch (const std::exception& e) {
        return {Status::Error, Reason::EvaluationException, e.what()};
    } catch (...) {
        return {Status::Error, Reason::EvaluationException, "non-standard exception"};
    }
    return {Status::Pass, Reason::None, {}};
}

inline void finite(double x) {
    if (!std::isfinite(x))
        throw NonFiniteResult("unrepresentable numerical evidence");
}

inline void vector_contract(const Vector& v, Index n) {
    if (v.size() != n)
        throw DimensionError("expected dimension " + std::to_string(n) + ", got " +
                             std::to_string(v.size()));
    if (!v.allFinite())
        throw NonFiniteResult("non-finite vector");
}

inline Vector scalar(double value) {
    return Vector::Constant(1, value);
}

struct Session {
    explicit Session(const VerificationOptions& o) : options(o) {
        report.settings = o.settings;
        report.model_id = o.model_id;
        report.sample_id = o.sample_id;
        report.metadata["domain_predicate"] = o.domain ? "provided" : "none";
    }
    const VerificationOptions& options;
    VerificationReport report;
    std::chrono::steady_clock::time_point start = std::chrono::steady_clock::now();

    void validate() const {
        try {
            options.settings.validate();
        } catch (const std::invalid_argument& e) {
            stop(Status::Error, Reason::InvalidConfiguration, e.what());
        }
    }
    template <class Function> Vector call(const std::string& scope, Call kind, Index n, Function function) {
        const auto i = static_cast<std::size_t>(kind);
        auto& local = report.calls_by_check[scope];
        auto& total = report.calls;
        if (total.attempted[i] >= options.settings.global_budget[i] ||
            local.attempted[i] >= options.settings.check_budget[i]) {
            stop(Status::Skipped, Reason::BudgetExhausted, "call budget exhausted in " + scope);
        }
        ++local.attempted[i];
        ++total.attempted[i];
        try {
            Vector value = function();
            vector_contract(value, n);
            return value;
        } catch (...) {
            ++local.failed[i];
            ++total.failed[i];
            throw;
        }
    }
    VerificationReport finish() {
        report.elapsed_seconds =
            std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
        return std::move(report);
    }
};

inline bool admissible(const Vector& x, const Bounds* bounds, const VerificationOptions& o) {
    if (bounds && o.settings.respect_bounds &&
        ((x.array() < bounds->lower().array()).any() || (x.array() > bounds->upper().array()).any()))
        return false;
    return !o.domain || o.domain(x);
}

Vector actual_direction(const Vector& raw, Index size, bool normalize);
DifferenceScan scan_direction(Session& session, const std::string& scope, const ForwardFunction& f,
                              const Vector& x, const Vector& v, const Vector& base, const Bounds* bounds);
Decision compare_scan(const DifferenceScan& scan, const Vector& analytic, const Vector* weight,
                      const Settings& settings, std::vector<StepEvidence>& evidence);
double safe_dot(const Vector& a, const Vector& b);

} // namespace physopt::verification::internal
