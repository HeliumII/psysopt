#include "physopt_c.h"
#include "physopt/operators/callback_operator.hpp"
#include "physopt/solvers/solve.hpp"
#include "physopt/verification/problem_verifier.hpp"
#include "physopt/verification/report_writer.hpp"

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <limits>
#include <memory>
#include <sstream>
#include <stdexcept>

using namespace physopt;

struct po_parameters { const ParameterView& view; };
struct po_problem {
    std::atomic_flag busy = ATOMIC_FLAG_INIT;
    VariableLayout variables;
    std::shared_ptr<const Objective> objective;
    std::vector<Constraint> constraints;
    std::shared_ptr<Parameters> parameters = std::make_shared<Parameters>();

    Problem assemble() const { return Problem(variables, objective, constraints, parameters); }
};
struct po_result { solvers::SolveResult result; };
struct po_report { int32_t summary; std::string markdown; };

namespace {
thread_local char diagnostic[512] = {};

struct ApiError {
    int32_t status;
    const char* message;
};
template<class F> int32_t boundary(F function) noexcept {
    diagnostic[0] = '\0';
    try {
        function();
        diagnostic[0] = '\0';  // Nested callback queries have their own status.
        return PO_OK;
    } catch (const ApiError& e) {
        std::snprintf(diagnostic,sizeof diagnostic,"%s",e.message);
        return e.status;
    } catch (const std::bad_alloc&) {
        std::snprintf(diagnostic,sizeof diagnostic,"allocation failed");
        return PO_MEMORY;
    } catch (const std::logic_error& e) {
        std::snprintf(diagnostic,sizeof diagnostic,"%s",e.what());
        return PO_INVALID;
    } catch (const std::exception& e) {
        std::snprintf(diagnostic,sizeof diagnostic,"%s",e.what());
        return PO_INTERNAL;
    } catch (...) {
        std::snprintf(diagnostic,sizeof diagnostic,"unexpected exception");
        return PO_INTERNAL;
    }
}

void require(bool ok, const char* why) {
    if (!ok) throw ApiError{PO_INVALID, why};
}
template<class T> void prepare(T** out) {
    require(out, "missing output handle slot");
    *out = nullptr;
}
Index size_for_vector(uint64_t n) {
    const auto limit = static_cast<uint64_t>(std::numeric_limits<Index>::max()) / sizeof(double);
    require(n > 0 && n <= limit, "invalid or unrepresentable vector length");
    return static_cast<Index>(n);
}
size_t size_for_counter(uint64_t value) {
    require(value <= std::numeric_limits<size_t>::max(), "unrepresentable budget");
    return static_cast<size_t>(value);
}
Vector vector_copy(const double* data, Index size) {
    require(data, "missing vector data");
    return Eigen::Map<const Vector>(data,size);
}
Bounds box(Index size, const double* lower, const double* upper) {
    const double inf = std::numeric_limits<double>::infinity();
    return Bounds(lower ? vector_copy(lower,size) : Vector::Constant(size,-inf),
                  upper ? vector_copy(upper,size) : Vector::Constant(size, inf));
}
struct Lease {
    explicit Lease(po_problem* p) : p_(p) {
        require(p_, "missing problem handle");
        if (p_->busy.test_and_set(std::memory_order_acquire))
            throw ApiError{PO_BUSY, "problem is in use"};
    }
    ~Lease() { p_->busy.clear(std::memory_order_release); }
    Lease(const Lease&) = delete;
    Lease& operator=(const Lease&) = delete;
private:
    po_problem* p_;
};

Vector invoke(po_eval_fn fn, void* user, const Vector& x, const ParameterView& p,
              const Vector* seed, Index output) {
    // An unwritten slot must fail the native finite-result check.
    Vector buffer = Vector::Constant(output,std::numeric_limits<double>::quiet_NaN());
    const po_parameters view{p};
    const auto code = fn(user, x.data(), static_cast<uint64_t>(x.size()), &view,
                         seed ? seed->data() : nullptr, seed ? static_cast<uint64_t>(seed->size()) : 0,
                         buffer.data(), static_cast<uint64_t>(output));
    if (code != 0) throw std::runtime_error("C callback returned " + std::to_string(code));
    return buffer;
}
class CallbackObjective final : public Objective {
public:
    CallbackObjective(Index n, po_eval_fn f, po_eval_fn g, void* user)
        : Objective(n), f_(f), g_(g), user_(user) {}
    bool supports_gradient() const noexcept override { return g_ != nullptr; }
private:
    double do_evaluate(const Vector& x, const ParameterView& p) const override {
        return invoke(f_,user_,x,p,nullptr,1)[0];
    }
    Vector do_gradient(const Vector& x, const ParameterView& p) const override {
        return invoke(g_,user_,x,p,nullptr,x.size());
    }
    po_eval_fn f_, g_;
    void* user_;
};
CallbackOperator::Product product(po_eval_fn fn, void* user, Index output) {
    if (!fn) return {};
    return [=](const Vector& x, const ParameterView& p, const Vector& seed) {
        return invoke(fn,user,x,p,&seed,output);
    };
}
solvers::Backend backend(int32_t b) {
    switch (b) {
    case PO_GD: return solvers::Backend::GradientDescent;
    case PO_LBFGS: return solvers::Backend::LBFGS;
    case PO_LBFGSB: return solvers::Backend::LBFGSB;
    default: throw ApiError{PO_INVALID,"unknown solver backend"};
    }
}
int32_t termination(TerminationStatus s) {
    using S = TerminationStatus;
    switch (s) {
    case S::Success: return PO_SUCCESS;
    case S::MaxIterations: return PO_MAX_ITERATIONS;
    case S::InvalidProblem: return PO_INVALID_PROBLEM;
    case S::UnsupportedCapability: return PO_UNSUPPORTED;
    case S::NumericalFailure: return PO_NUMERICAL_FAILURE;
    case S::Infeasible: return PO_INFEASIBLE;
    case S::NotImplemented: return PO_NOT_IMPLEMENTED;
    case S::MaxEvaluations: return PO_MAX_EVALUATIONS;
    case S::TimeLimit: return PO_TIME_LIMIT;
    case S::LineSearchFailed: return PO_LINE_SEARCH_FAILED;
    case S::Cancelled: return PO_CANCELLED;
    case S::CallbackFailure: return PO_CALLBACK_FAILURE;
    case S::VerificationFailed: return PO_VERIFICATION_FAILED;
    case S::Stalled: return PO_STALLED;
    }
    throw std::runtime_error("unmapped termination status");
}
int32_t verification_code(verification::Status s) {
    using S = verification::Status;
    switch (s) {
    case S::Pass: return PO_VERIFY_PASS;
    case S::Fail: return PO_VERIFY_FAIL;
    case S::Inconclusive: return PO_VERIFY_INCONCLUSIVE;
    case S::Skipped: return PO_VERIFY_SKIPPED;
    case S::NotApplicable: return PO_VERIFY_NOT_APPLICABLE;
    case S::Error: return PO_VERIFY_ERROR;
    }
    throw std::runtime_error("unmapped verification status");
}
} // namespace

int32_t PO_CALL po_get_abi_version(uint32_t* major, uint32_t* minor) {
    return boundary([&] {
        require(major && minor && major != minor, "expected two version outputs");
        *major = PO_ABI_MAJOR;
        *minor = PO_ABI_MINOR;
    });
}
const char* PO_CALL po_last_error(void) { return diagnostic; }
int32_t PO_CALL po_options_init(po_options* o) {
    return boundary([&] {
        require(o && o->struct_size >= sizeof(*o), "invalid options prefix");
        const solvers::SolveOptions defaults;
        *o = {sizeof(*o), PO_GD, 0, defaults.max_iterations, defaults.max_evaluations,
              defaults.gradient_tol, nullptr, nullptr};
    });
}
int32_t PO_CALL po_problem_create(uint64_t length, const double* x, const double* lower,
                                 const double* upper, po_eval_fn f, po_eval_fn g,
                                 void* user, po_problem** out) {
    return boundary([&] {
        prepare(out);
        require(f, "missing objective value callback");
        const Index n = size_for_vector(length);
        auto p = std::make_unique<po_problem>();
        p->variables.add({"x",{n},vector_copy(x,n),box(n,lower,upper)});
        p->objective = std::make_shared<CallbackObjective>(n,f,g,user);
        *out = p.release();
    });
}
int32_t PO_CALL po_problem_destroy(po_problem* p) {
    return boundary([&] {
        if (p && p->busy.test_and_set(std::memory_order_acquire))
            throw ApiError{PO_BUSY,"cannot destroy an active problem"};
        delete p;
    });
}
int32_t PO_CALL po_problem_set_parameter(po_problem* p, const char* name, const double* x, uint64_t n) {
    return boundary([&] {
        Lease guard(p);
        require(name && *name, "missing parameter name");
        p->parameters->set(name,vector_copy(x,size_for_vector(n)));
    });
}
int32_t PO_CALL po_parameter_get(const po_parameters* p, const char* name, const double** data, uint64_t* n) {
    return boundary([&] {
        require(data && n,"missing parameter outputs");
        *data = nullptr;
        *n = 0;
        require(p && name && *name,"missing parameter snapshot or name");
        const auto& v = p->view.at(name);
        *data = v.data();
        *n = static_cast<uint64_t>(v.size());
    });
}
int32_t PO_CALL po_problem_add_constraint(po_problem* p, uint64_t length, const double* lower,
        const double* upper, po_eval_fn forward, po_eval_fn jvp, po_eval_fn vjp, void* user) {
    return boundary([&] {
        Lease guard(p);
        require(forward,"missing constraint forward callback");
        const Index m = size_for_vector(length), n = p->variables.dimension();
        auto op = std::make_shared<CallbackOperator>(n,m,
            [=](const Vector& x, const ParameterView& view) { return invoke(forward,user,x,view,nullptr,m); },
            product(jvp,user,m),product(vjp,user,n));
        p->constraints.emplace_back(op,box(m,lower,upper));
    });
}
int32_t PO_CALL po_solve(po_problem* p, const po_options* o, po_result** out) {
    return boundary([&] {
        prepare(out);
        Lease guard(p);
        solvers::SolveOptions options;
        if (o) {
            require(o->struct_size >= sizeof(*o), "invalid options prefix");
            require(o->preflight == 0 || o->preflight == 1, "invalid preflight flag");
            options.backend = backend(o->backend);
            options.max_iterations = size_for_counter(o->max_iterations);
            options.max_evaluations = size_for_counter(o->max_evaluations);
            options.gradient_tol = o->gradient_tol;
            options.preflight = o->preflight != 0;
            if (o->cancelled)
                options.cancelled = [fn=o->cancelled,user=o->cancel_user] { return fn(user) != 0; };
        }
        *out = new po_result{solvers::solve(p->assemble(),options)};
    });
}
int32_t PO_CALL po_result_get_info(const po_result* r, po_result_info* info) {
    return boundary([&] {
        require(r && info && info->struct_size >= sizeof(*info),"invalid result or info prefix");
        const auto& s = r->result;
        const double absent = std::numeric_limits<double>::quiet_NaN();
        *info = {sizeof(*info),termination(s.status),s.solution ? 1 : 0,s.iterations,s.objective_evaluations,
                 s.gradient_evaluations,s.final_evaluations,s.objective_value.value_or(absent),
                 s.projected_gradient_norm.value_or(absent),s.constraint_violation.value_or(absent)};
    });
}
int32_t PO_CALL po_result_message(const po_result* r, const char** message) {
    return boundary([&] {
        require(r && message,"missing result or message output");
        *message = r->result.message.c_str();
    });
}
int32_t PO_CALL po_result_copy_x(const po_result* r, double* out, uint64_t capacity, uint64_t* length) {
    return boundary([&] {
        require(r && length,"missing result or length output");
        const auto& x = r->result.solution;
        const uint64_t n = x ? static_cast<uint64_t>(x->size()) : 0;
        *length = n;
        if (!out) {
            require(capacity == 0,"null output with nonzero capacity");
            return;
        }
        if (capacity < n) throw ApiError{PO_CAPACITY,"insufficient solution buffer"};
        if (n) std::copy_n(x->data(),n,out);
    });
}
int32_t PO_CALL po_result_destroy(po_result* r) { return boundary([&] { delete r; }); }
int32_t PO_CALL po_verify(po_problem* p, const double* x, uint64_t n, uint64_t seed, po_report** out) {
    return boundary([&] {
        prepare(out);
        Lease guard(p);
        require(size_for_vector(n) == p->variables.dimension(),"verification input dimension mismatch");
        verification::VerificationOptions o;
        o.settings.seed = seed;
        o.settings.allow_one_sided = true;
        o.settings.required = {verification::Check::Gradient};
        if (!p->constraints.empty()) {
            o.settings.required.insert(verification::Check::Jvp);
            o.settings.required.insert(verification::Check::Vjp);
        }
        auto r = verification::verify_problem(p->assemble(),vector_copy(x,p->variables.dimension()),o);
        std::ostringstream stream;
        verification::write_markdown(r,stream);
        *out = new po_report{verification_code(r.summary()),stream.str()};
    });
}
int32_t PO_CALL po_report_summary(const po_report* r, int32_t* summary) {
    return boundary([&] {
        require(r && summary,"missing report or summary output");
        *summary = r->summary;
    });
}
int32_t PO_CALL po_report_markdown(const po_report* r, const char** text) {
    return boundary([&] {
        require(r && text,"missing report or text output");
        *text = r->markdown.c_str();
    });
}
int32_t PO_CALL po_report_destroy(po_report* r) { return boundary([&] { delete r; }); }
