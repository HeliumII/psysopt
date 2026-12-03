"""Run a configured CT, ILT or MPC workflow and save its stage trace."""
import argparse
import importlib
import json
from pathlib import Path
from physopt_apps import common, workflows

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("app",choices=["ct","ilt","mpc"])
    parser.add_argument("--profile",default="smoke")
    parser.add_argument("--config",type=Path)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--resume",action="store_true")
    a=parser.parse_args()
    model=importlib.import_module(f"physopt_apps.{a.app}.model")
    loader=model.acquisition.load_config if a.app=="ct" else getattr(model,"load_config",common.config)
    s=loader(a.config or Path(model.__file__).with_name("config.json"),a.profile)
    a.output.mkdir(parents=True,exist_ok=True)
    flow={"ct":workflows.ct_workflow,"ilt":workflows.ilt_workflow,"mpc":workflows.mpc_workflow}[a.app]()
    r=flow.run({},config=s,checkpoint=a.output/"checkpoint.json",resume=a.resume)
    details={k:v for k,v in r.outputs.items() if k.endswith((".metrics",".quality",".rolling"))}
    common.write_json(a.output/"workflow.json",{"status":r.status,"nodes":r.nodes,"outputs":details})
    if r.status!="SUCCESS": raise SystemExit(1)
    print(a.app,r.status,a.output/"workflow.json")
