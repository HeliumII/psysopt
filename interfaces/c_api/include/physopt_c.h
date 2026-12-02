#ifndef PHYSOPT_C_H
#define PHYSOPT_C_H
#include <stdint.h>

#if defined(_WIN32)
# define PO_CALL __cdecl
# if defined(PHYSOPT_C_BUILD)
#  define PO_API __declspec(dllexport)
# else
#  define PO_API __declspec(dllimport)
# endif
#else
# define PO_CALL
# define PO_API __attribute__((visibility("default")))
#endif
#ifdef __cplusplus
extern "C" {
#endif

#define PO_ABI_MAJOR 0u
#define PO_ABI_MINOR 1u
enum { PO_OK=0, PO_INVALID=1, PO_CAPACITY=2, PO_MEMORY=3, PO_INTERNAL=4, PO_BUSY=5 };
enum { PO_GD=0, PO_LBFGS=1, PO_LBFGSB=2 };
enum {
    PO_SUCCESS=0, PO_MAX_ITERATIONS, PO_INVALID_PROBLEM, PO_UNSUPPORTED,
    PO_NUMERICAL_FAILURE, PO_INFEASIBLE, PO_NOT_IMPLEMENTED, PO_MAX_EVALUATIONS,
    PO_TIME_LIMIT, PO_LINE_SEARCH_FAILED, PO_CANCELLED, PO_CALLBACK_FAILURE,
    PO_VERIFICATION_FAILED, PO_STALLED
};
enum { PO_VERIFY_PASS=0, PO_VERIFY_FAIL, PO_VERIFY_INCONCLUSIVE, PO_VERIFY_SKIPPED,
       PO_VERIFY_NOT_APPLICABLE, PO_VERIFY_ERROR };

typedef struct po_problem po_problem;
typedef struct po_result po_result;
typedef struct po_report po_report;
typedef struct po_parameters po_parameters;

/* Outputs must be filled completely. Return 0 for success. The seed is NULL for
   value, gradient and Forward, length n for JVP, length m for VJP. */
typedef int32_t (PO_CALL *po_eval_fn)(void *user, const double *x, uint64_t n,
    const po_parameters *parameters, const double *seed, uint64_t seed_len,
    double *out, uint64_t out_len);
typedef int32_t (PO_CALL *po_cancel_fn)(void *user); /* nonzero requests cancellation */

typedef struct po_options {
    uint64_t struct_size;
    int32_t backend;
    int32_t preflight;
    uint64_t max_iterations;
    uint64_t max_evaluations;
    double gradient_tol;
    po_cancel_fn cancelled;
    void *cancel_user;
} po_options;

typedef struct po_result_info {
    uint64_t struct_size;
    int32_t termination;
    int32_t has_solution;
    uint64_t iterations;
    uint64_t objective_calls;
    uint64_t gradient_calls;
    uint64_t final_calls;
    /* Absent diagnostics use NaN. */
    double objective;
    double projected_gradient_norm;
    double max_violation;
} po_result_info;

PO_API int32_t PO_CALL po_get_abi_version(uint32_t *major, uint32_t *minor);
/* Thread-local UTF-8/ASCII diagnostic, valid until next ABI call on this thread. */
PO_API const char *PO_CALL po_last_error(void);
PO_API int32_t PO_CALL po_options_init(po_options *options);

/* One flat variable of length n. Each present bound array contains n elements.
   NULL lower/upper denotes an unbounded side. All input vectors are copied. */
PO_API int32_t PO_CALL po_problem_create(uint64_t n, const double *initial,
    const double *lower, const double *upper, po_eval_fn value, po_eval_fn gradient,
    void *user, po_problem **out);
PO_API int32_t PO_CALL po_problem_destroy(po_problem *problem);
PO_API int32_t PO_CALL po_problem_set_parameter(po_problem *problem, const char *name,
    const double *value, uint64_t length);
/* Only valid inside the callback; returned buffer belongs to its snapshot. */
PO_API int32_t PO_CALL po_parameter_get(const po_parameters *parameters, const char *name,
    const double **data, uint64_t *length);
PO_API int32_t PO_CALL po_problem_add_constraint(po_problem *problem, uint64_t m,
    const double *lower, const double *upper, po_eval_fn forward, po_eval_fn jvp,
    po_eval_fn vjp, void *user);

PO_API int32_t PO_CALL po_solve(po_problem *problem, const po_options *options, po_result **out);
PO_API int32_t PO_CALL po_result_get_info(const po_result *result, po_result_info *info);
PO_API int32_t PO_CALL po_result_message(const po_result *result, const char **message);
/* (NULL, 0) queries length. Capacity is measured in doubles. */
PO_API int32_t PO_CALL po_result_copy_x(const po_result *result, double *out,
    uint64_t capacity, uint64_t *length);
PO_API int32_t PO_CALL po_result_destroy(po_result *result);

/* Require coverage of the objective gradient and all nonempty constraint
   derivative products. Bounds permit explicit one-sided finite differences. */
PO_API int32_t PO_CALL po_verify(po_problem *problem, const double *x, uint64_t n,
    uint64_t seed, po_report **out);
PO_API int32_t PO_CALL po_report_summary(const po_report *report, int32_t *summary);
/* Borrowed UTF-8/ASCII Markdown bytes (NUL-terminated); valid until report destruction. */
PO_API int32_t PO_CALL po_report_markdown(const po_report *report, const char **text);
PO_API int32_t PO_CALL po_report_destroy(po_report *report);
#ifdef __cplusplus
}
#endif
#endif
