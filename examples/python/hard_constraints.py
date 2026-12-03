"""Small hard-constrained reconstruction, mask design and cart-pole examples."""
import json
from pathlib import Path
import numpy as np
import physopt as po
from physopt_apps import common
from physopt_apps.ct import model as ct
from physopt_apps.ilt import model as ilt
from physopt_apps.mpc.shooting import compare


def average(weights):
    return po.CallbackOperator(weights.size,1,lambda x,p: np.array([weights@x]),
        lambda x,p,d: np.array([weights@d]),lambda x,p,w: weights*w[0],linear=True)


def material():
    s = common.config(Path(ct.__file__).with_name("config.json"),"smoke")
    scan = ct.Reconstruction(s)
    region = np.zeros(scan.shape)
    region[:,3:8,3:8] = 1.
    basis = np.stack((1-region.ravel(),region.ravel()),axis=1)
    a = np.column_stack([scan.op.forward(np.ascontiguousarray(b)) for b in basis.T])
    data = a@np.array([.008,.020])
    p = po.Problem(np.array([.01,.025]),lambda x,p: .5*np.mean((a@x-data)**2),
                   lambda x,p: a.T@(a@x-data)/len(data),(np.zeros(2),np.full(2,.1)),
                   [(average(np.array([0.,1.])),np.array([.018]),np.array([.022]))])
    r = po.solve(p,"sqp",gradient_tol=1e-8)
    if not r.success: raise RuntimeError(r.message)
    return {"attenuation_per_mm":r.x.tolist(),"kkt":r.kkt,"source":"simulated two-material cone-beam projections"}


def mask():
    s = common.config(Path(ilt.__file__).with_name("config.json"),"smoke")
    _,cost,_ = ilt.build_problem(s)
    basis = np.column_stack((cost.target.ravel(),1-cost.target.ravel()))
    weights = basis.mean(axis=0)
    p = po.Problem(np.array([.65,.15]),lambda x,p: cost.value(basis@x,p),
                   lambda x,p: basis.T@cost.gradient(basis@x,p),(np.zeros(2),np.ones(2)),
                   [(average(weights),np.array([.14]),np.array([.28]))])
    r = po.solve(p,"sqp",gradient_tol=2e-6)
    if not r.success: raise RuntimeError(r.message)
    return {"open_fraction":float(weights@r.x),"kkt":r.kkt}


if __name__ == "__main__":
    print(json.dumps({"ct":material(),"ilt":mask(),"multiple_shooting":compare()},indent=2))
