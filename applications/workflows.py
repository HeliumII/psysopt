"""Registered research workflows for cone-beam CT, lithography and simulated control."""
import time
import numpy as np
import physopt as po
from physopt.workflow import Workflow, Task, Port, bounded_loop
from . import common, _app_kernels
from .ct import acquisition, model as ct
from .ilt import model as ilt
from .mpc import model as mpc


def ct_workflow():
    def load(args,cfg):
        return {"scan":acquisition.load(cfg)}
    def split(a,cfg):
        n=len(a["scan"][2]); stride=cfg["holdout_every"]
        if type(stride) is not int or not 2<=stride<=n: raise ValueError("Invalid holdout spacing")
        ids=np.arange(n); held=ids[stride-1::stride]
        return {"views":(np.delete(ids,held),held)}
    def fit(a,cfg):
        p,cost,_=ct.build_problem(cfg,acquisition_data=a["scan"],view_split=a["views"])
        r,metrics=common.solve(p,cfg)
        if not r.success: raise RuntimeError(r.message)
        return {"volume":r.x,"metrics":dict(metrics,unit="1/mm",coordinates="volume z,y,x; endpoints x,y,z",
                                            training_views=a["views"][0].tolist())}
    def heldout(a,cfg):
        geometry,grid,data,_,source=a["scan"]
        ids=a["views"][1]; sources,pixels=acquisition.endpoints(geometry)
        center=np.asarray(grid["center"])
        op=po.Operator(_app_kernels.ct_projector(grid["shape"],grid["spacing"],
            (sources[ids]-center).reshape(-1,3),(pixels[ids]-center).reshape(-1,3)))
        diff=op.forward(a["volume"])-data[ids].ravel()
        return {"quality":{"rmse":float(np.sqrt(np.mean(diff**2))),"heldout":ids.tolist(),"projection_unit":"dimensionless","source":source}}
    scan=Port("load.scan",tuple); views=Port("split.views",tuple)
    return Workflow({},[Task("load",{},{"scan":tuple},load),Task("split",{"scan":scan},{"views":tuple},split),
        Task("fit",{"scan":scan,"views":views},{"volume":np.ndarray,"metrics":dict},fit),
        Task("heldout",{"scan":scan,"views":views,"volume":Port("fit.volume",np.ndarray)},{"quality":dict},heldout)])


def ilt_workflow():
    def optimize(a,cfg):
        p,c,_=ilt.build_problem(cfg)
        r,metrics=common.solve(p,cfg)
        if not r.success: raise RuntimeError(r.message)
        return {"mask":r.x.reshape(c.target.shape),"target":c.target,"metrics":metrics}
    def threshold(a,cfg):
        return {"binary":(a["mask"]>=cfg["mask_threshold"]).astype(float)}
    def quality(a,cfg):
        image=a["binary"]; intensity=np.zeros_like(image)
        for weight,mode in zip(cfg["weights"],cfg["modes"]):
            kernel=np.array(mode["real"])+1j*np.array(mode["imag"])
            h,w=kernel.shape
            padded=np.pad(image,((h-1,h-1),(w-1,w-1)))
            field=np.zeros_like(image,dtype=complex)
            for u,v in np.ndindex(h,w):
                i,j=h-1+h//2-u,w-1+w//2-v
                field+=kernel[u,v]*padded[i:i+image.shape[0],j:j+image.shape[1]]
            intensity+=weight*abs(field)**2
        resist=np.exp(-np.logaddexp(0.,-cfg["slope"]*(intensity-cfg["intensity_threshold"])))
        return {"quality":{"binary_rmse":float(np.sqrt(np.mean((resist-a["target"])**2))),
                           "open_fraction":float(image.mean())}}
    return Workflow({},[Task("optimize",{},{"mask":np.ndarray,"target":np.ndarray,"metrics":dict},optimize),
        Task("threshold",{"mask":Port("optimize.mask",np.ndarray)},{"binary":np.ndarray},threshold),
        Task("reimage",{"binary":Port("threshold.binary",np.ndarray),"target":Port("optimize.target",np.ndarray)},
             {"quality":dict},quality)])


def mpc_step():
    def measure(a,c): return {"state":np.array(a["state"],dtype=float)}
    def update(a,c): return {"parameters":{"measured":a["state"].tolist()}}
    def optimize(a,c):
        # The objective reads the measured state from the immutable solve snapshot.
        cache={}
        def tracking(snapshot):
            if snapshot.version not in cache:
                _,cost=mpc.build_problem(c,snapshot["measured"],a["guess"])
                cache[snapshot.version]=cost
            return cache[snapshot.version]
        lim=np.full(c["horizon"],float(c["force_limit"]))
        p=po.Problem(a["guess"],lambda x,s:tracking(s).value(x,s),lambda x,s:tracking(s).gradient(x,s),(-lim,lim))
        p.set_parameter("measured",np.asarray(a["params"]["measured"]))
        start=time.perf_counter();r,metrics=common.solve(p,c)
        if not r.success: raise RuntimeError(r.message)
        return {"plan":r.x,"metrics":dict(metrics,parameter_version=r.parameter_version,seconds=time.perf_counter()-start)}
    def validate(a,c):
        if (not np.isfinite(a["plan"]).all() or max(abs(a["plan"]))>c["force_limit"]+1e-10
                or a["metrics"]["seconds"]>c.get("deadline_s",float("inf"))):
            raise RuntimeError("Plan failed force or solve-deadline validation")
        return {"force":float(a["plan"][0])}
    def apply(a,c):
        state=mpc.simulate_step(c,a["state"],a["force"],c["substeps"])
        return {"next":state,"shifted":np.r_[a["plan"][1:],a["plan"][-1]]}
    plan=Port("solve.plan",np.ndarray); state=Port("measure.state",np.ndarray)
    return Workflow({"state":np.ndarray,"guess":np.ndarray},[
        Task("measure",{"state":Port("input.state",np.ndarray)},{"state":np.ndarray},measure),
        Task("update",{"state":state},{"parameters":dict},update),
        Task("solve",{"params":Port("update.parameters",dict),"guess":Port("input.guess",np.ndarray)},
             {"plan":np.ndarray,"metrics":dict},optimize),
        Task("validate",{"plan":plan,"metrics":Port("solve.metrics",dict)},{"force":float},validate),
        Task("apply",{"state":state,"force":Port("validate.force",float),"plan":plan},
             {"next":np.ndarray,"shifted":np.ndarray},apply)])


def mpc_workflow():
    def rolling(a,c):
        flow=mpc_step()
        def step(state,index):
            r=flow.run(state,config=c)
            nxt=r.require("apply.next")
            return {"state":nxt,"guess":r.outputs["apply.shifted"]},dict(step=index,force=r.outputs["validate.force"],
                   state=nxt.tolist(),metrics=r.outputs["solve.metrics"],nodes=r.nodes)
        end,traces=bounded_loop({"state":np.array(c["initial_state"]),"guess":np.zeros(c["horizon"])},
                                step,max_steps=c["closed_loop_steps"])
        return {"rolling":{"final_state":end["state"].tolist(),"steps":traces}}
    return Workflow({},[Task("simulate",{},{"rolling":dict},rolling,checkpoint=True)])
