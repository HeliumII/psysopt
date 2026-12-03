"""PhysOpt's CPU float64 modelling, derivative verification and solver interfaces."""
from . import _native

Result = _native.Result
VerificationReport = _native.VerificationReport
ParameterView = _native.ParameterView
def available(method):
    if method == "sqp":
        return True
    if method == "trust-constr":
        from importlib.util import find_spec
        return find_spec("scipy") is not None
    return _native.available(method)


class _Hooks:
    """Python-visible owner for callbacks, including closures that capture their model."""
    def __init__(self, **hooks):
        for name, func in hooks.items():
            if func is not None and not callable(func):
                raise TypeError(f"{name} must be callable")
            setattr(self, name, func)


class Operator:
    """Vector model with optional Jacobian and transpose products."""
    def __init__(self, native, owners=()):
        self._native = native
        self._owners = tuple(owners)

    @property
    def input_size(self):
        return self._native.input_size

    @property
    def output_size(self):
        return self._native.output_size

    @property
    def has_jvp(self):
        return self._native.has_jvp

    @property
    def has_vjp(self):
        return self._native.has_vjp

    def forward(self, x):
        return self._native.forward(x)

    def jvp(self, x, v):
        return self._native.jvp(x, v)

    def vjp(self, x, w):
        return self._native.vjp(x, w)


class CallbackOperator(Operator):
    def __init__(self, n, m, forward, jvp=None, vjp=None, *, linear=False):
        if not callable(forward):
            raise TypeError("forward must be callable")
        hooks = _Hooks(forward=forward, jvp=jvp, vjp=vjp)
        native = _native.callback_operator(n, m, hooks, jvp is not None, vjp is not None, linear)
        super().__init__(native, (hooks,))


class Objective:
    def __init__(self, native, owners=()):
        self._native = native
        self._owners = tuple(owners)


class SquaredL2Loss(Objective):
    """Half the squared Euclidean norm of model(x) - target."""
    def __init__(self, model, target):
        super().__init__(_native.squared_l2_loss(model._native, target), (model,))


class Variable:
    """Named flat initial values, optional shape, and (lower, upper) vector bounds."""
    def __init__(self, name, initial, shape=None, bounds=None):
        if shape is None:
            shape = (len(initial),)
        self._native = _native.Variable(name, shape, initial, bounds)

    @property
    def dimension(self):
        return self._native.dimension


class Problem:
    """Problem with a callback objective fun(x, snapshot) or a native Objective."""
    def __init__(self, x0, objective, jac=None, bounds=None, constraints=(), *, value_and_grad=None):
        self._initialize((Variable("x", x0, bounds=bounds),), objective, jac, constraints, value_and_grad)

    @classmethod
    def from_variables(cls, variables, objective, jac=None, constraints=(), *, value_and_grad=None):
        problem = cls.__new__(cls)
        problem._initialize(tuple(variables), objective, jac, constraints, value_and_grad)
        return problem

    def _initialize(self, variables, objective, jac, constraints, value_and_grad):
        if isinstance(objective, Objective):
            if jac is not None or value_and_grad is not None:
                raise ValueError("native objectives provide their own gradient capability")
        else:
            if not callable(objective):
                raise TypeError("objective must be an Objective or a callable")
            if value_and_grad is not None and jac is None:
                raise ValueError("value_and_grad requires an independent jac callback")
            hooks = _Hooks(fun=objective, jac=jac, value_and_grad=value_and_grad)
            native = _native.callback_objective(sum(v.dimension for v in variables), hooks,
                                                jac is not None, value_and_grad is not None)
            objective = Objective(native, (hooks,))
        self._objective = objective
        self._constraints = tuple(constraints)
        blocks = [_native.Constraint(op._native, (lo, hi)) for op, lo, hi in self._constraints]
        self._native = _native.Problem([v._native for v in variables], objective._native, blocks)

    @property
    def dimension(self):
        return self._native.dimension

    def set_parameter(self, name, values):
        self._native.set_parameter(name, values)

    def value(self, x):
        return self._native.value(x)

    def gradient(self, x):
        return self._native.gradient(x)

    def value_and_grad(self, x):
        """Return (objective value, flat gradient) at x using one parameter snapshot."""
        return self._native.value_and_grad(x)

    def constraints(self, x):
        return self._native.constraints(x)


class GraphBuilder:
    def __init__(self, input_size):
        self._native = _native.GraphBuilder(input_size)
        self._operators = []

    def variable(self, offset, size):
        return self._native.variable(offset, size)

    def parameter(self, name, size):
        return self._native.parameter(name, size)

    def constant(self, value):
        return self._native.constant(value)

    def apply(self, operator, parents):
        node = self._native.apply(operator._native, parents)
        self._operators.append(operator)
        return node

    def objective(self, output):
        return Objective(self._native.objective(output), self._operators)

    def operator(self, outputs):
        return Operator(self._native.operator(outputs), self._operators)


def solve(problem, method="gd", *, max_iterations=1000, max_evaluations=10000,
          gradient_tol=1e-6, preflight=False, cancelled=None, **backend_options):
    """Solve a frozen problem and inspect the returned status and diagnostics."""
    if method in ("sqp", "trust-constr"):
        from .constrained import native_sqp, trust_constr
        backend = native_sqp if method == "sqp" else trust_constr
        return backend(problem, max_iterations=max_iterations, max_evaluations=max_evaluations,
                       gradient_tol=gradient_tol, preflight=preflight, cancelled=cancelled, **backend_options)
    if backend_options:
        raise TypeError(f"Unsupported options for {method}: {', '.join(backend_options)}")
    return _native.solve(problem._native, method, max_iterations, max_evaluations,
                         gradient_tol, preflight, cancelled)


def minimize(fun, x0, jac=None, bounds=None, method="gd", **options):
    """Minimize a scalar callback fun(x) with an optional analytic gradient jac(x)."""
    if not callable(fun) or (jac is not None and not callable(jac)):
        raise TypeError("fun and supplied jac must be callable")
    value = lambda x, params: fun(x)
    gradient = None if jac is None else lambda x, params: jac(x)
    return solve(Problem(x0, value, gradient, bounds), method, **options)


def verify(model, x, *, seed=42, allow_one_sided=False, required=()):
    """Run derivative verification. Inspect status, checks, markdown() or csv()."""
    if isinstance(model, Problem):
        run = _native.verify_problem
    elif isinstance(model, Operator):
        run = _native.verify_operator
    else:
        raise TypeError("verify expects a Problem or Operator")
    return run(model._native, x, seed, allow_one_sided, required)


from . import ops

__all__ = ["CallbackOperator", "GraphBuilder", "Objective", "Operator", "ParameterView",
           "Problem", "Result", "SquaredL2Loss", "Variable", "VerificationReport", "available",
           "minimize", "ops", "solve", "verify"]
