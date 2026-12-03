"""Fit frozen neural transitions and compare receding-horizon control on an independent plant."""
import argparse
import hashlib
import json
from pathlib import Path
import time
import numpy as np
import physopt as po
from physopt.neural import NeuralOperator
from physopt.planning import plan_box
from physopt.workflow import Workflow, Task, bounded_loop
from .. import common
from ..mpc import model as mpc
from ..mpc.shooting import build as multiple_shooting


def true_step(s,x,u):
    return mpc.simulate_step(dict(s,cart_mass=1.15*s["cart_mass"],pole_mass=.9*s["pole_mass"]),
                             x,float(u)-.32*x[2],8)


def nominal_batch(s,x,u):
    """Vectorized RK4 of the cart-pole equations, independently checked against the C++ step."""
    def flow(z):
        sn,cs=np.sin(z[:,1]),np.cos(z[:,1])
        acc=(u+s["pole_mass"]*sn*(s["length"]*z[:,3]**2-s["gravity"]*cs))/(s["cart_mass"]+s["pole_mass"]*sn**2)
        return np.column_stack((z[:,2],z[:,3],acc,(s["gravity"]*sn-cs*acc)/s["length"]))
    dt=s["dt"]
    k1=flow(x);k2=flow(x+.5*dt*k1);k3=flow(x+.5*dt*k2);k4=flow(x+dt*k3)
    return x+dt/6*(k1+2*k2+2*k3+k4)


def trajectories(s,seed,count,ood=False):
    seq=[]
    for idx in range(count):
        rng=np.random.default_rng([seed,idx])
        span=np.array([.16,.13,.28,.4])*(2.2 if ood else 1.)
        state=rng.uniform(-span,span); rows=[]
        for _ in range(10):
            u=rng.uniform(-3.5,3.5)*(1.3 if ood else 1.)
            nxt=true_step(s,state,u)
            rows.append((np.r_[state,u],nxt));state=nxt
        seq.append((f"{seed}/{idx}",rows))
    return seq


def fit_models(s,train,seed):
    import torch
    from torch import nn
    samples=[row for _,seq in train for row in seq]
    x=np.stack([row[0] for row in samples]); y=np.stack([row[1] for row in samples])
    center=x.mean(axis=0); scale=x.std(axis=0); z=(x-center)/scale
    rng=np.random.default_rng(seed)
    w=rng.normal(0,.5,(5,36)); b=rng.uniform(-1,1,36)
    phi=np.column_stack((z,np.tanh(z@w+b),np.ones(len(z))))
    class Features(nn.Module):
        def __init__(self,coeff):
            super().__init__()
            for name,a in (("w",w),("b",b),("coeff",coeff)): self.register_buffer(name,torch.tensor(a))
        def forward(self,a):
            features=torch.cat((a,torch.tanh(a@self.w+self.b),torch.ones_like(a[..., :1])),dim=-1)
            return features@self.coeff
    nominal=nominal_batch(s,x[:,:4],x[:,4])
    models={}
    for name,target in [("neural",y),("hybrid",y-nominal)]:
        coeff=np.linalg.solve(phi.T@phi+1e-6*np.eye(phi.shape[1]),phi.T@target)
        models[name]=NeuralOperator(Features(coeff),(5,),(4,),center=center,scale=scale,model_id="cartpole-"+name+"-v1")
    return models,{"center":center.tolist(),"scale":scale.tolist(),"hidden_features":36,"ridge":1e-6,
                   "training_rows":len(x),"training_sha256":hashlib.sha256(np.c_[x,y].tobytes()).hexdigest()}


class Transition:
    def __init__(self,s,name,neural):
        self.s,self.name,self.neural=s,name,neural
        plant=mpc.plant(s);dt=s["dt"]
        def jac(z): return plant.step_jacobian(z[:4],z[4],dt)
        if name=="neural": self.operator=neural;return
        def f(z,p):
            y=plant.step(z[:4],z[4],dt)
            return y if neural is None else y+neural.forward(z)
        def j(z,p,v):
            y=jac(z)@v
            return y if neural is None else y+neural.jvp(z,v)
        def a(z,p,w):
            y=jac(z).T@w
            return y if neural is None else y+neural.vjp(z,w)
        self.operator=po.CallbackOperator(5,4,f,j,a)

    @property
    def version(self): return self.neural.version if self.neural is not None else "analytic-rk4-v1"

    def batch(self,x,u):
        if self.name=="analytic": return nominal_batch(self.s,x,u)
        learned=self.neural.forward_batch(np.column_stack((x,u)))
        return learned if self.name=="neural" else nominal_batch(self.s,x,u)+learned


def prediction(t,sequences):
    one=[];multi=[]
    for _,samples in sequences:
        z=np.stack([row[0] for row in samples]); y=np.stack([row[1] for row in samples])
        one.extend((t.batch(z[:,:4],z[:,4])-y).ravel())
        state=z[:1,:4]
        for i in range(len(z)):
            state=t.batch(state,z[i:i+1,4]);multi.extend((state[0]-y[i]).tolist())
    return {"one_step_rmse":float(np.sqrt(np.mean(np.square(one)))),
            "ten_step_rollout_rmse":float(np.sqrt(np.mean(np.square(multi))))}


def rollout_cost(t,s,state,actions):
    x=np.tile(state,(len(actions),1));cost=np.zeros(len(actions))
    q,p,ref=map(np.asarray,(s["Q"],s["P"],s["reference_state"]))
    for u in actions.T:
        cost+=((x-ref)**2)@q+s["R"]*u**2
        x=t.batch(x,u)
    return cost+((x-ref)**2)@p


def control(t,s,initial,seed):
    horizon,steps=5,7
    limit=np.full(horizon,float(s["force_limit"]))
    def rolling(args,c):
        def step(old,index):
            x,warm=old;start=time.perf_counter()
            r=plan_box(lambda batch:rollout_cost(t,s,x,batch),-limit,limit,initial=warm,
                       population=36,iterations=5,elite_fraction=.2,seed=seed+index)
            if not r.usable or not np.isfinite(r.x).all() or np.any(np.abs(r.x)>limit): raise RuntimeError(r.status)
            elapsed=time.perf_counter()-start;u=r.x[0]
            nxt=true_step(s,x,u)
            real_cost=float((x-np.asarray(s["reference_state"]))**2@np.asarray(s["Q"])+s["R"]*u*u)
            return (nxt,np.r_[r.x[1:],r.x[-1]]),dict(u=float(u),true_stage_cost=real_cost,
                seconds=elapsed,predicted_plan_cost=r.fun,evaluations=r.evaluations,clipped=r.clipped_components,
                deadline_miss=elapsed>s["dt"],checked_violation=float(np.max(np.maximum(abs(r.x)-limit,0))))
        (end,_),rows=bounded_loop((initial,np.zeros(horizon)),step,max_steps=steps)
        return {"metrics":{"true_closed_loop_cost":sum(r["true_stage_cost"] for r in rows)+float(end**2@np.asarray(s["P"])),
                "tracking_norm":float(np.linalg.norm(end)),"max_input_violation":max(r["checked_violation"] for r in rows),
                "deadline_misses":sum(r["deadline_miss"] for r in rows),"steps":rows}}
    result=Workflow({},[Task("plan",{},{"metrics":dict},rolling,version=t.version)]).run({},config={"seed":seed,"horizon":horizon})
    return result.require("plan.metrics")


def experiment(seed=42):
    import torch
    torch.set_num_threads(1)
    s=common.config(Path(mpc.__file__).with_name("config.json"),"smoke")
    training=trajectories(s,seed,28); test=trajectories(s,seed+100,6); outside=trajectories(s,seed+200,6,True)
    learned,meta=fit_models(s,training,seed)
    result={"seed":seed,"torch":str(torch.__version__),"training":meta,
            "train_ids":[k for k,_ in training],"test_ids":[k for k,_ in test],"ood_ids":[k for k,_ in outside],
            "plant":{"cart_mass_factor":1.15,"pole_mass_factor":.9,"viscous_force":.32,"rk4_substeps":8},"models":{}}
    states=[np.array(s["initial_state"]),np.array([-.04,-.08,.01,.02]),np.array([.08,.10,-.02,.05])]
    z=np.r_[states[0],.15]
    for name in ["analytic","neural","hybrid"]:
        t=Transition(s,name,learned.get(name))
        np.testing.assert_allclose(t.batch(z[None,:4],z[4:])[0],t.operator.forward(z),atol=2e-12)
        obj=po.Problem(z,po.SquaredL2Loss(t.operator,np.zeros(4)))
        operator=po.verify(t.operator,z,seed=seed,required=("jvp","vjp","adjoint"))
        objective=po.verify(obj,z,seed=seed,required=("gradient",))
        if operator.status!="PASS" or objective.status!="PASS": raise RuntimeError("Transition derivative verification failed")
        pairs=[]
        for i,state in enumerate(states):
            try: pairs.append(dict(status="Success",**control(t,s,state,seed+1000*i)))
            except RuntimeError as e: pairs.append(dict(status="Failed",reason=str(e)))
        result["models"][name]=dict(version=t.version,operator=operator.status,objective=objective.status,
            heldout=prediction(t,test),ood=prediction(t,outside),control=pairs,
            failed_runs=sum(r["status"]!="Success" for r in pairs))
    p,_=multiple_shooting(dict(s,horizon=5))
    baseline=po.solve(p,"sqp",gradient_tol=2e-6)
    if not baseline.success: raise RuntimeError(baseline.message)
    result["analytic_multiple_shooting_reference"]={"cost":baseline.fun,"kkt":baseline.kkt}
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,required=True);parser.add_argument("--seed",type=int,default=42)
    a=parser.parse_args(); data=experiment(a.seed)
    a.output.mkdir(parents=True,exist_ok=True);common.write_json(a.output/"world-model.json",data)
    if any(m["failed_runs"] for m in data["models"].values()): raise SystemExit(1)
    print(a.output/"world-model.json")


if __name__=="__main__": main()
