"""A synchronous, typed task DAG for explicitly registered host functions."""
from dataclasses import dataclass, field
import copy
import hashlib
import json
import os
from pathlib import Path
import re
import tempfile
import time
import numpy as np


def digest(value):
    """Hash typed data without invoking object serialization."""
    def visit(x):
        if isinstance(x,np.ndarray):
            if x.dtype.hasobject: raise TypeError("Object arrays are not workflow data")
            return ["array",x.dtype.str,x.shape,hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()]
        if isinstance(x,np.generic): return visit(x.item())
        if isinstance(x,dict):
            if any(not isinstance(k,str) for k in x): raise TypeError("Expected string record keys")
            return ["record",[(k,visit(x[k])) for k in sorted(x)]]
        if isinstance(x,(tuple,list)): return [type(x).__name__,[visit(i) for i in x]]
        if x is None or type(x) in (int,str,float,bool): return [type(x).__name__,x]
        raise TypeError(f"Unsupported workflow data {type(x).__name__}")
    return hashlib.sha256(json.dumps(visit(value),allow_nan=False,separators=(",",":")).encode()).hexdigest()


@dataclass(frozen=True)
class Port:
    source: str
    kind: type


@dataclass(frozen=True)
class Task:
    name: str
    inputs: dict
    outputs: dict
    run: object
    version: str = "1"
    when: object = None
    checkpoint: bool = False


@dataclass
class Run:
    status: str
    nodes: dict
    outputs: dict = field(default_factory=dict)

    def require(self,port):
        if self.status!="SUCCESS":
            errors={k:v.get("error",v["status"]) for k,v in self.nodes.items() if v["status"]!="SUCCESS"}
            raise RuntimeError(str(errors))
        return self.outputs[port]


class Workflow:
    def __init__(self,inputs,tasks):
        self.inputs=dict(inputs)
        tasks=list(tasks)
        self.tasks={t.name:t for t in tasks}
        if len(tasks)!=len(self.tasks) or not 0<len(tasks)<=128: raise ValueError("Invalid number or duplicate tasks")
        types={f"input.{key}":kind for key,kind in self.inputs.items()}
        for t in tasks:
            if t.name=="input" or not re.fullmatch(r"[A-Za-z]\w*",t.name) or not t.version:
                raise ValueError("Invalid task ID or version")
            for key,kind in t.outputs.items():
                if not re.fullmatch(r"[A-Za-z]\w*",key) or not isinstance(kind,type):
                    raise ValueError("Invalid output port")
                types[f"{t.name}.{key}"]=kind
        parents={}
        for t in tasks:
            parents[t.name]=set()
            for port in t.inputs.values():
                if types.get(port.source)!=port.kind: raise ValueError(f"Unknown or mismatched port {port.source}")
                source=port.source.split(".")[0]
                if source!="input": parents[t.name].add(source)
        self.order=[]
        while len(self.order)<len(tasks):
            ready=[t for t in self.tasks if t not in self.order and parents[t].issubset(self.order)]
            if not ready: raise ValueError("Workflow DAG contains a cycle")
            self.order.extend(ready)
        self.parents=parents

    def run(self,inputs,*,config=None,cancelled=None,checkpoint=None,resume=False):
        config=copy.deepcopy({} if config is None else config)
        if set(inputs)!=set(self.inputs) or any(type(inputs[k]) is not t for k,t in self.inputs.items()):
            raise ValueError("Workflow inputs do not match declared ports")
        schema=[(n,self.tasks[n].version,[(k,p.source,p.kind.__name__) for k,p in self.tasks[n].inputs.items()],
                 [(k,v.__name__) for k,v in self.tasks[n].outputs.items()]) for n in self.order]
        fingerprint=digest([schema,inputs,config])
        path=Path(checkpoint) if checkpoint is not None else None
        saved={}
        if resume:
            if path is None: raise ValueError("Resume requires a checkpoint")
            if path.stat().st_size>4_000_000: raise ValueError("Oversized checkpoint")
            data=json.loads(path.read_text(encoding="utf-8"))
            if data.get("schema")!="workflow/1" or data.get("fingerprint")!=fingerprint: raise ValueError("Stale checkpoint")
            saved=data["nodes"]
        values={"input."+k:copy.deepcopy(v) for k,v in inputs.items()}
        records={n:{"status":"PENDING"} for n in self.order}
        was_cancelled=False
        for name in self.order:
            t=self.tasks[name]; row=records[name]
            if was_cancelled or (cancelled and cancelled()):
                was_cancelled=True; row["status"]="CANCELLED"; continue
            if any(records[p]["status"]!="SUCCESS" for p in self.parents[name]):
                row["status"]="SKIPPED"; continue
            args={k:copy.deepcopy(values[p.source]) for k,p in t.inputs.items()}
            start=time.perf_counter()
            row.update(status="RUNNING",version=t.version,input_hash=digest(args),config_hash=digest(config))
            try:
                if t.when is not None and not t.when(args,copy.deepcopy(config)):
                    row["status"]="SKIPPED";continue
                cached=saved.get(name) if t.checkpoint and resume else None
                if cached is not None:
                    out=cached["outputs"]
                    if cached["input_hash"]!=row["input_hash"] or cached["output_hash"]!=digest(out):
                        raise ValueError("Checkpoint content or inputs changed")
                    row["resumed"]=True
                else:
                    out=t.run(args,copy.deepcopy(config))
                if not isinstance(out,dict) or set(out)!=set(t.outputs) or any(type(out[k]) is not typ for k,typ in t.outputs.items()):
                    raise ValueError("Task output ports do not match declaration")
                row["output_hash"]=digest(out)
                if path is not None and t.checkpoint:
                    # Checkpoints own only JSON values whose types survive a strict round trip.
                    json_out=json.loads(json.dumps(out,allow_nan=False))
                    if digest(json_out)!=row["output_hash"]: raise ValueError("Checkpoint requires JSON-stable values")
                    saved[name]={"input_hash":row["input_hash"],"output_hash":row["output_hash"],"outputs":json_out}
                    path.parent.mkdir(exist_ok=True,parents=True)
                    with tempfile.NamedTemporaryFile("w",dir=path.parent,delete=False,encoding="utf-8") as f:
                        json.dump(dict(schema="workflow/1",fingerprint=fingerprint,nodes=saved),f,allow_nan=False)
                    os.replace(f.name,path)
                values.update({name+"."+k:copy.deepcopy(v) for k,v in out.items()})
                row["status"]="SUCCESS"
            except Exception as e:
                row.update(status="FAILED",error=f"{type(e).__name__}: {e}")
            finally: row["seconds"]=time.perf_counter()-start
        statuses={r["status"] for r in records.values()}
        status="FAILED" if "FAILED" in statuses else "CANCELLED" if was_cancelled else "SUCCESS"
        return Run(status,records,{k:v for k,v in values.items() if not k.startswith("input.")})


def bounded_loop(state, step, *, max_steps, stop=None, cancelled=None):
    if type(max_steps) is not int or not 0<=max_steps<=10000: raise ValueError("Invalid loop bound")
    state=copy.deepcopy(state)
    traces=[]
    for index in range(max_steps):
        if cancelled and cancelled(): raise RuntimeError("Loop cancelled")
        if stop and stop(state): break
        state,trace=step(copy.deepcopy(state),index)
        traces.append(trace)
    return state,traces
