"""Hard-constrained optimization on a frozen PhysOpt Problem."""
from dataclasses import dataclass
import numpy as np
from . import _native


@dataclass
class ConstrainedResult:
    status: str
    message: str
    x: object = None
    fun: object = None
    kkt: object = None
    layout: tuple = ()
    multipliers: object = None
    initial_violation: object = None
    parameter_version: int = 0
    iterations: int = 0
    evaluations: int = 0
    damped_updates: int = 0
    skipped_updates: int = 0
    step_lengths: tuple = ()

    @property
    def success(self):
        return self.status == "Success"

    @property
    def constraint_violation(self):
        return None if self.kkt is None else self.kkt["primal"]


@dataclass(frozen=True)
class WarmStart:
    problem: object
    version: int
    x: np.ndarray
    multipliers: np.ndarray


def warm_start(problem, result):
    if result.multipliers is None or getattr(result, "_owner", None) is not problem:
        raise ValueError("The result must have SQP multipliers from this problem")
    return WarmStart(problem, result.parameter_version, result.x.copy(), result.multipliers.copy())


def native_sqp(problem, *, max_iterations, max_evaluations, gradient_tol, preflight, cancelled, warm=None):
    data = None
    if warm is not None:
        if not isinstance(warm, WarmStart) or warm.problem is not problem:
            raise ValueError("Incompatible SQP warm start")
        data = (warm.version, warm.x, warm.multipliers)
    result = ConstrainedResult(**_native.sqp(problem._native, max_iterations, max_evaluations,
                                            gradient_tol, preflight, cancelled, data))
    result._owner = problem
    return result


def original_kkt(x, c, grad, jac, bounds, vc, vx):
    """Signed multipliers are positive on upper sides and negative on lower sides."""
    lo, hi, cl, cu = bounds
    z, lower, upper, v = np.r_[c,x], np.r_[cl,lo], np.r_[cu,hi], np.r_[vc,vx]
    free = lower != upper
    below, above = free & np.isfinite(lower), free & np.isfinite(upper)
    lower_mu, upper_mu = np.maximum(-v,0), np.maximum(v,0)
    maximum = lambda a: float(np.max(a, initial=0.))
    return dict(stationarity=maximum(np.abs(grad + jac.T@vc + vx)),
                primal=max(maximum(lower-z),maximum(z-upper)),
                dual=max(maximum(lower_mu[free & ~below]),maximum(upper_mu[free & ~above])),
                complementarity=max(maximum(np.abs(lower_mu[below]*(z[below]-lower[below]))),
                                    maximum(np.abs(upper_mu[above]*(upper[above]-z[above])))))


def trust_constr(problem, *, max_iterations, max_evaluations, gradient_tol, preflight, cancelled,
                sparse_jacobian=None, objective_hvp=None, constraint_hvp=None, linear_constraints=False):
    """SciPy trust-constr. Sparse Jacobians use a fixed row/column pattern per solve."""
    from scipy import sparse
    from scipy.optimize import BFGS, Bounds, NonlinearConstraint, minimize
    from scipy.sparse.linalg import LinearOperator
    p = problem._native
    snap = p.snapshot()
    bounds = p.bounds
    lo, hi, cl, cu = bounds
    n, m = len(lo), len(cl)
    large = n > 128 or m > 256
    result = ConstrainedResult("UnsupportedCapability","Analytic products or sparse Hessian actions required",
                               parameter_version=snap.version)
    if (not p.has_gradient or (m and sparse_jacobian is None and not p.has_constraint_jvp)
            or (large and (objective_hvp is None or (m and (sparse_jacobian is None
                or (constraint_hvp is None and not linear_constraints)))))):
        return result
    if not np.isfinite(gradient_tol) or gradient_tol <= 0 or max_iterations < 1 or max_evaluations < 1:
        raise ValueError("Positive tolerance and budgets required")
    if preflight:
        from . import verify
        report=verify(problem,p.initial)
        if report.status != "PASS" or report.parameter_version != snap.version:
            result.status, result.message = "VerificationFailed","Derivative preflight failed"
            return result

    class Budget(Exception):
        pass

    def call(fn, *args):
        if result.evaluations >= max_evaluations:
            raise Budget()
        result.evaluations += 1
        return fn(*args)

    def value(x): return call(p.frozen_value,np.ascontiguousarray(x),snap)
    def grad(x): return call(p.frozen_gradient,np.ascontiguousarray(x),snap)
    def cons(x): return call(p.frozen_constraints,np.ascontiguousarray(x),snap)
    pattern = None

    def jac(x):
        nonlocal pattern
        if sparse_jacobian is not None:
            raw = call(sparse_jacobian,x.copy(),snap)
            if not sparse.issparse(raw) or raw.shape != (m,n):
                raise ValueError("Expected sparse Jacobian with shape (m,n)")
            j = raw.tocsr(copy=True)
            j.sum_duplicates()
            j.sort_indices()
            if np.iscomplexobj(j.data) or not np.isfinite(j.data).all():
                raise ValueError("Expected finite real sparse Jacobian")
            signature = (j.indptr.tobytes(),j.indices.tobytes())
            if pattern is not None and pattern != signature:
                raise ValueError("Jacobian sparsity pattern changed during solve")
            pattern = signature
            return j
        if not m: return sparse.csr_matrix((0,n))
        eye = np.eye(n)
        return np.column_stack([call(p.frozen_jvp,np.ascontiguousarray(x),snap,d) for d in eye])

    def action(fn, *args):
        def product(d):
            out = np.asarray(call(fn,*args,np.ascontiguousarray(d).reshape(n)))
            if out.shape != (n,) or np.iscomplexobj(out) or not np.isfinite(out).all():
                raise ValueError("Expected a finite real Hessian product of length n")
            return out
        return LinearOperator((n,n),matvec=product,dtype=np.float64)

    bh = np.isfinite(lo).any() or np.isfinite(hi).any()
    constraints = []
    if m:
        hess = BFGS()
        if linear_constraints: hess = lambda x,v: sparse.csr_matrix((n,n))
        elif constraint_hvp is not None: hess = lambda x,v: action(constraint_hvp,x.copy(),snap,v.copy())
        constraints = [NonlinearConstraint(cons,cl,cu,jac=jac,hess=hess)]
    try:
        x0 = p.initial
        c0 = cons(x0)
        result.initial_violation = float(max(0,np.max(np.r_[lo-x0,x0-hi,cl-c0,c0-cu])))
        res = minimize(value,x0,method="trust-constr",jac=grad,
                       hess=(lambda x: action(objective_hvp,x.copy(),snap)) if objective_hvp else BFGS(),
                       bounds=Bounds(lo,hi) if bh else None,constraints=constraints,
                       callback=lambda x,state: bool(cancelled and cancelled()),
                       options=dict(maxiter=max_iterations,gtol=max(5e-15,min(1e-11,.02*gradient_tol**2)),
                                    initial_barrier_parameter=min(1e-5,gradient_tol*.1),
                                    sparse_jacobian=sparse_jacobian is not None or large))
        result.x, result.fun, result.iterations = res.x.copy(),float(res.fun),int(res.nit)
        vc = np.asarray(res.v[0]) if m else np.empty(0)
        vx = np.asarray(res.v[-1]) if bh else np.zeros(n)
        result.kkt = original_kkt(res.x,cons(res.x),grad(res.x),jac(res.x),bounds,vc,vx)
        result.multipliers = np.r_[vc,vx]
        result.layout = tuple((i,"signed") for i in range(m+n))
        result.message = str(res.message)
        result.status = ("Success" if res.success and max(result.kkt.values()) <= gradient_tol
                         else "Cancelled" if res.status == 3 else "MaxIterations" if res.status == 0
                         else "VerificationFailed")
    except Budget:
        result.status,result.message = "MaxEvaluations","Model evaluation budget reached"
    return result
