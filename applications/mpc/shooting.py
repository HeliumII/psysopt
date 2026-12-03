"""Multiple shooting with hard dynamics, cart travel, angle, and force limits."""
from pathlib import Path
import numpy as np
import physopt as po
from .. import common
from . import model


def build(settings):
    n = settings["horizon"]
    dynamics, dt = model.plant(settings), settings["dt"]
    x0 = np.asarray(settings["initial_state"])
    ref = np.asarray(settings["reference_state"])
    weights = np.vstack([np.tile(settings["Q"],(n,1)),settings["P"]])
    offset = 4*(n+1)
    def split(z): return z[:offset].reshape(n+1,4), z[offset:]
    def value(z,p):
        x,u = split(z)
        return float(np.sum((x-ref)**2*weights) + settings["R"]*(u@u))
    def grad(z,p):
        x,u = split(z)
        return np.r_[(2*(x-ref)*weights).ravel(),2*settings["R"]*u]
    def dynamics_residual(z,p):
        x,u = split(z)
        return np.concatenate([x[i+1]-dynamics.step(x[i],u[i],dt) for i in range(n)])
    def jvp(z,p,d):
        x,u = split(z)
        dx,du = split(d)
        return np.concatenate([dx[i+1]-dynamics.step_jacobian(x[i],u[i],dt)@np.r_[dx[i],du[i]]
                               for i in range(n)])
    def vjp(z,p,w):
        x,u = split(z)
        dx,du = np.zeros_like(x),np.zeros_like(u)
        for i,weight in enumerate(w.reshape(n,4)):
            adj = dynamics.step_jacobian(x[i],u[i],dt).T@weight
            dx[i] -= adj[:4]; dx[i+1] += weight; du[i] = -adj[4]
        return np.r_[dx.ravel(),du]
    def sparse_jac(z,p):
        from scipy.sparse import coo_matrix
        x,u = split(z)
        rows,cols,vals = [],[],[]
        for i in range(n):
            j = -dynamics.step_jacobian(x[i],u[i],dt)
            for row in range(4):
                inds = [4*i+k for k in range(4)] + [offset+i,4*(i+1)+row]
                rows.extend([4*i+row]*6); cols.extend(inds); vals.extend([*j[row],1.])
        return coo_matrix((vals,(rows,cols)),shape=(4*n,offset+n))
    u = np.zeros(n)
    path = [x0]
    for force in u: path.append(dynamics.step(path[-1],force,dt))
    initial = np.r_[np.ravel(path),u]
    high = np.r_[x0,np.tile([.5,.35,np.inf,np.inf],n),np.full(n,settings["force_limit"])]
    low = -high.copy()
    low[:4] = x0
    op = po.CallbackOperator(initial.size,4*n,dynamics_residual,jvp,vjp)
    zeros = np.zeros(4*n)
    return po.Problem(initial,value,grad,(low,high),[(op,zeros,zeros)]), sparse_jac


def compare(horizon=3):
    s = common.config(Path(model.__file__).with_name("config.json"),"smoke")
    s["horizon"] = horizon
    single,_ = model.build_problem(s,np.asarray(s["initial_state"]),np.zeros(horizon))
    one = po.solve(single,"lbfgsb",gradient_tol=1e-8)
    p,j = build(s)
    rows = {}
    for method,kwargs in [("sqp",{}),("trust-constr",{"sparse_jacobian":j})]:
        r = po.solve(p,method,gradient_tol=2e-6,**kwargs)
        if not r.success: raise RuntimeError(f"{method}: {r.status} {r.message} {r.kkt}")
        rows[method] = {"cost":r.fun,"kkt":r.kkt,"dynamics_max":float(np.max(np.abs(p.constraints(r.x)))),
                        "single_control_difference":float(np.max(np.abs(r.x[-horizon:]-one.x)))}
    if not one.success: raise RuntimeError(one.message)
    return rows
