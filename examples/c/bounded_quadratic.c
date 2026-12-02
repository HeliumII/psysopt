#include "physopt_c.h"
#include <inttypes.h>
#include <math.h>
#include <stdio.h>
#include <string.h>

/* f(x,y) = (x-3)^2 + 2(y+1)^2,  (x,y) in [0,2] x [0,4]. */
static int32_t PO_CALL value(void *user, const double *x, uint64_t n, const po_parameters *p,
        const double *seed, uint64_t seed_len, double *out, uint64_t m) {
    (void)user; (void)p; (void)seed;
    if (n != 2 || m != 1 || seed_len) return 1;
    out[0] = (x[0]-3)*(x[0]-3) + 2*(x[1]+1)*(x[1]+1);
    return 0;
}
static int32_t PO_CALL gradient(void *user, const double *x, uint64_t n, const po_parameters *p,
        const double *seed, uint64_t seed_len, double *out, uint64_t m) {
    (void)user; (void)p; (void)seed;
    if (n != 2 || m != 2 || seed_len) return 1;
    out[0] = 2*(x[0]-3);
    out[1] = 4*(x[1]+1);
    return 0;
}

#define TRY(call) do { if ((call) != PO_OK) { fprintf(stderr, "%s\n", po_last_error()); goto done; } } while (0)
int main(int argc, char **argv) {
    const double x0[2] = {1,1}, lower[2] = {0,0}, upper[2] = {2,4};
    uint32_t major = 0, minor = 0;
    uint64_t length = 0;
    double x[2] = {0,0};
    po_problem *problem = NULL;
    po_result *result = NULL;
    po_report *report = NULL;
    po_result_info info = { sizeof(po_result_info) };
    int32_t summary = PO_VERIFY_ERROR;
    int rc = 1;

    TRY(po_get_abi_version(&major,&minor));
    if (major != PO_ABI_MAJOR || minor < PO_ABI_MINOR) goto done;
    TRY(po_problem_create(2,x0,lower,upper,value,gradient,NULL,&problem));
    TRY(po_verify(problem,x0,2,42,&report));
    TRY(po_report_summary(report,&summary));
    TRY(po_solve(problem,NULL,&result));
    TRY(po_result_get_info(result,&info));
    TRY(po_result_copy_x(result,NULL,0,&length));
    if (length != 2) goto done;
    TRY(po_result_copy_x(result,x,2,&length));
    if (argc == 2 && strcmp(argv[1], "--csv") == 0) {
        puts("status,verification,x0,x1,f,projected_gradient,violation,iterations,objective_calls,gradient_calls,final_calls");
        printf("%s,%s,%.17g,%.17g,%.17g,%.17g,%.17g,%" PRIu64 ",%" PRIu64 ",%" PRIu64 ",%" PRIu64 "\n",
               info.termination == PO_SUCCESS ? "Success" : "Failure",summary == PO_VERIFY_PASS ? "PASS" : "FAIL",
               x[0],x[1],info.objective,info.projected_gradient_norm,info.max_violation,
               info.iterations,info.objective_calls,info.gradient_calls,info.final_calls);
    } else {
        printf("ABI %u.%u, x=(%.10g, %.10g), f=%.10g, projected_gradient=%.3g, verification=%d\n",
               (unsigned)major,(unsigned)minor,x[0],x[1],info.objective,info.projected_gradient_norm,(int)summary);
    }
    if (info.termination == PO_SUCCESS && summary == PO_VERIFY_PASS && fabs(x[0]-2)<1e-9 &&
        fabs(x[1])<1e-9 && fabs(info.objective-3)<1e-9 && info.projected_gradient_norm<=1e-6)
        rc = 0;
done:
    po_report_destroy(report);
    po_result_destroy(result);
    po_problem_destroy(problem);
    return rc;
}
