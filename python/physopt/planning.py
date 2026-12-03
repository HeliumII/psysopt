"""Seeded cross-entropy planning for bounded continuous actions."""
from dataclasses import dataclass
import numpy as np


@dataclass
class Plan:
    status: str
    x: object
    fun: object
    evaluations: int
    iterations: int
    clipped_components: int
    valid_samples: int
    seed: int
    model_version: object = None

    @property
    def usable(self):
        return self.x is not None


def plan_box(batch_cost,lower,upper,*,initial=None,population=64,iterations=8,elite_fraction=.15,
             smoothing=.75,variance_floor=1e-6,seed=42,budget=None,cancelled=None):
    """Return the best evaluated finite sample under independent clipped Gaussian proposals."""
    lo,hi=np.asarray(lower,dtype=float),np.asarray(upper,dtype=float)
    if (lo.ndim!=1 or not lo.size or hi.shape!=lo.shape or not np.isfinite(np.r_[lo,hi]).all()
            or (lo>hi).any()): raise ValueError("Expected finite ordered action bounds")
    if (type(population) is not int or population<2 or type(iterations) is not int or iterations<1
            or type(seed) is not int or seed<0 or not 0<elite_fraction<=1 or not 0<smoothing<=1
            or not np.isfinite(variance_floor) or variance_floor<=0):
        raise ValueError("Invalid CEM distribution or sampling options")
    if budget is None: budget=population*iterations
    if type(budget) is not int or budget<=0 or population*lo.size>4_000_000:
        raise ValueError("Invalid evaluation or allocation budget")
    mean=.5*lo+.5*hi if initial is None else np.array(initial,dtype=float,copy=True)
    if mean.shape!=lo.shape or not np.isfinite(mean).all() or (mean<lo).any() or (mean>hi).any():
        raise ValueError("Initial mean must be within action bounds")
    rng=np.random.default_rng(seed); var=(.5*hi-.5*lo)**2
    if not np.isfinite(var).all(): raise ValueError("Action interval exceeds FP64 range")
    plan=Plan("BudgetCompleted",None,None,0,0,0,0,seed)
    for _ in range(iterations):
        if cancelled and cancelled(): plan.status="Cancelled";break
        count=min(population,budget-plan.evaluations)
        if not count: break
        raw=mean+rng.standard_normal((count,lo.size))*np.sqrt(var)
        raw[0]=mean
        candidates=np.clip(raw,lo,hi)
        plan.clipped_components+=int(np.count_nonzero(raw!=candidates))
        candidates.flags.writeable=False
        scores=np.asarray(batch_cost(candidates))
        if scores.shape!=(count,) or scores.dtype.kind not in "fi":
            raise ValueError("Expected one real score per candidate")
        plan.evaluations+=count; plan.iterations+=1
        valid=np.flatnonzero(np.isfinite(scores))
        plan.valid_samples+=len(valid)
        if not len(valid): continue
        order=valid[np.argsort(scores[valid],kind="stable")]
        best=order[0]
        if plan.fun is None or scores[best]<plan.fun:
            plan.x=candidates[best].copy(); plan.fun=float(scores[best])
        elite=candidates[order[:max(1,int(np.ceil(count*elite_fraction)))]]
        mean=(1-smoothing)*mean+smoothing*elite.mean(axis=0)
        mean=np.clip(mean,lo,hi)
        var=np.maximum((1-smoothing)*var+smoothing*elite.var(axis=0),variance_floor)
        var[lo==hi]=0.
    if plan.x is None and plan.status!="Cancelled": plan.status="NoFiniteCandidate"
    return plan


def cem(problem,**options):
    """Evaluate candidates through one frozen native objective, with hard box bounds."""
    p=problem._native
    lo,hi,cl,_=p.bounds
    if cl.size: raise ValueError("CEM supports only variable bounds")
    snap=p.snapshot()
    def score(x):
        try: return p.frozen_value(x,snap)
        except (ValueError,FloatingPointError) as e:
            if "finite" not in str(e).lower(): raise
            return np.inf
    options.setdefault("initial",p.initial)
    result=plan_box(lambda batch:np.array([score(x) for x in batch]),lo,hi,**options)
    result.model_version=snap.version
    return result
