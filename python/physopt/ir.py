"""Version 0.1 declarative compiler for registered PhysOpt graph operations."""
import hashlib
import io
import json
import math
from pathlib import Path, PureWindowsPath
import re
import numpy as np
from . import GraphBuilder, Problem, Variable, ops, solve, verify

MAX_DIM = 4096
MAX_BYTES = 1024*1024


def fields(obj,required,optional=()):
    if type(obj) is not dict or set(required)-obj.keys() or obj.keys()-set(required)-set(optional):
        raise ValueError(f"Expected fields {required}, optional {optional}")


def records(x):
    if type(x) is not list or len(x)>128: raise ValueError("Expected a bounded array of declarations")
    return x


def identifier(x):
    if not isinstance(x,str) or not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]{0,63}",x):
        raise ValueError("Invalid identifier")
    return x


def shape_size(shape):
    if type(shape) is not list or not 1<=len(shape)<=4 or any(type(v) is not int or not 1<=v<=MAX_DIM for v in shape):
        raise ValueError("Invalid shape")
    n=math.prod(shape)
    if n>MAX_DIM: raise ValueError("Shape exceeds element budget")
    return n


def vector(value,n,root=None,missing=None):
    if isinstance(value,dict):
        fields(value,("file","sha256"))
        name=value["file"]
        if root is None or not isinstance(name,str) or not re.fullmatch(r"[a-zA-Z0-9_./-]+\.npy",name):
            raise ValueError("Invalid data reference")
        path=Path(name)
        if PureWindowsPath(name).drive or path.is_absolute() or ".." in path.parts: raise ValueError("Invalid data path")
        root=Path(root).resolve(); path=(root/path).resolve()
        if root not in path.parents: raise ValueError("Data reference outside configured root")
        with path.open("rb") as f: data=f.read(MAX_BYTES+1)
        if len(data)>MAX_BYTES or hashlib.sha256(data).hexdigest()!=value["sha256"]: raise ValueError("Data checksum or size")
        f=io.BytesIO(data)
        if np.lib.format.read_magic(f)!=(1,0): raise ValueError("Expected NPY v1")
        shape,_,dtype=np.lib.format.read_array_header_1_0(f)
        if shape!=(n,) or dtype!=np.dtype("<f8") or len(data)-f.tell()!=8*n: raise ValueError("Invalid NPY header")
        a=np.frombuffer(f.read(),dtype="<f8").astype(float,copy=True)
        if not np.isfinite(a).all(): raise ValueError("Nonfinite data")
        return a
    if type(value) is not list or len(value)!=n: raise ValueError("Wrong flat vector length")
    if any(not (v is None and missing is not None) and
           (type(v) not in (int,float) or not math.isfinite(v)) for v in value):
        raise ValueError("Expected finite numeric values")
    return np.array([missing if v is None else v for v in value],dtype=np.float64)


class CompiledProblem:
    def __init__(self,document,problem,parameters,initial,solver,check):
        self._document=document; self.problem=problem
        self._parameters=parameters; self.initial=initial; self.solver=solver; self.check=check

    def dumps(self):
        return json.dumps(self._document,sort_keys=True,allow_nan=False)

    def update(self,name,values):
        if name not in self._parameters: raise ValueError("Unknown parameter")
        a=vector(list(np.asarray(values).tolist()),self._parameters[name])
        self.problem.set_parameter(name,a)
        for d in self._document["parameters"]:
            if d["name"]==name: d["value"]=a.tolist()

    def solve(self):
        if self.check:
            report=verify(self.problem,self.initial,required=("gradient",))
            if report.status!="PASS": raise ValueError("IR derivative verification: "+report.status)
        return solve(self.problem,**self.solver)


def compile_json(text,*,data_root=None):
    if type(text) is not str or len(text.encode())>MAX_BYTES: raise ValueError("Invalid IR text size")
    def pairs(items):
        result=dict(items)
        if len(result)!=len(items): raise ValueError("Duplicate JSON key")
        return result
    def invalid(value): raise ValueError("Invalid numeric token "+value)
    try: doc=json.loads(text,object_pairs_hook=pairs,parse_constant=invalid)
    except (RecursionError,OverflowError) as e: raise ValueError("JSON resource limit") from e
    stack=[(doc,0)]; count=0
    while stack:
        obj,depth=stack.pop();count+=1
        if depth>24 or count>65536: raise ValueError("IR resource limit")
        if isinstance(obj,(list,dict)): stack.extend((v,depth+1) for v in (obj.values() if isinstance(obj,dict) else obj))
    fields(doc,("schema_version","variables","parameters","operators","objective","constraints","solver","verification"),("dtype",))
    if doc["schema_version"]!="0.1" or doc.get("dtype","float64")!="float64": raise ValueError("Unsupported IR version or dtype")
    names=set()
    def register(name):
        name=identifier(name)
        if name in names: raise ValueError("Duplicate ID "+name)
        names.add(name); return name
    variables=[]; initial=[]; specs=[]; shapes={}; offset=0; has_bounds=False
    for d in records(doc["variables"]):
        fields(d,("name","shape","initial"),("lower","upper"))
        name=register(d["name"]); n=shape_size(d["shape"])
        x=vector(d["initial"],n,data_root)
        lo=vector(d.get("lower",[None]*n),n,data_root,-np.inf)
        hi=vector(d.get("upper",[None]*n),n,data_root,np.inf)
        if (lo>hi).any() or (x<lo).any() or (x>hi).any(): raise ValueError("Invalid bounds or initial point")
        has_bounds |= bool(np.isfinite(lo).any() or np.isfinite(hi).any())
        shapes[name]=tuple(d["shape"])
        specs.append((name,offset,n)); offset+=n
        if offset>MAX_DIM: raise ValueError("Variable dimension budget")
        variables.append(Variable(name,x,shape=d["shape"],bounds=(lo,hi))); initial.extend(x)
    if not offset: raise ValueError("Missing variables")
    graph=GraphBuilder(offset)
    nodes={name:(graph.variable(start,n),n) for name,start,n in specs}
    params={}
    for d in records(doc["parameters"]):
        fields(d,("name","shape","value"))
        name=register(d["name"]); n=shape_size(d["shape"])
        shapes[name]=tuple(d["shape"])
        params[name]=vector(d["value"],n,data_root); nodes[name]=(graph.parameter(name,n),n)
    pending={}
    for d in records(doc["operators"]):
        fields(d,("id","type","inputs"),("version","config"))
        if d.get("version","1")!="1" or d["type"] not in ("subtract","weighted_squared_l2","sum"):
            raise ValueError("Unknown registered operator or version")
        inputs=records(d["inputs"])
        for source in inputs: identifier(source)
        pending[register(d["id"])]=d
    total=offset+sum(map(len,params.values()))
    while pending:
        ready=[(k,d) for k,d in pending.items() if all(i in nodes for i in d["inputs"])]
        if not ready: raise ValueError("Cycle or unresolved reference")
        for name,d in ready:
            parents=[nodes[k] for k in d["inputs"]]; cfg=d.get("config",{})
            if not parents: raise ValueError("Missing input")
            node,n=parents[0]; total+=4*n
            if total>131072: raise ValueError("Graph element budget")
            if d["type"]=="subtract":
                fields(cfg,())
                if len(parents)!=2 or shapes[d["inputs"][0]]!=shapes[d["inputs"][1]]:
                    raise ValueError("Subtract input shape mismatch")
                shapes[name]=shapes[d["inputs"][0]]
                nodes[name]=(graph.apply(ops.subtract(n),[node,parents[1][0]]),n)
            else:
                if len(parents)!=1: raise ValueError("Expected one input")
                if d["type"]=="weighted_squared_l2":
                    fields(cfg,("weights",)); weights=vector(cfg["weights"],n,data_root)
                    if (weights<0).any(): raise ValueError("Weights must be nonnegative")
                    squares=graph.apply(ops.square(n),[node])
                    node=graph.apply(ops.multiply(n),[squares,graph.constant(weights)])
                else: fields(cfg,())
                nodes[name]=(graph.apply(ops.sum(n),[node]),1)
                shapes[name]=(1,)
            del pending[name]
    obj=nodes.get(identifier(doc["objective"]))
    if obj is None or obj[1]!=1: raise ValueError("Expected a scalar objective reference")
    constraints=[]
    for d in records(doc["constraints"]):
        fields(d,("operator","lower","upper"))
        ref=nodes.get(identifier(d["operator"]))
        if ref is None: raise ValueError("Unknown constraint")
        node,n=ref
        bounds=(vector(d["lower"],n,data_root,-np.inf),vector(d["upper"],n,data_root,np.inf))
        constraints.append((graph.operator([node]),*bounds))
    opt=doc["solver"];fields(opt,("type",),("max_iterations","gradient_tol"))
    method=opt["type"]
    if method not in ("lbfgsb","lbfgs","gd","sqp","trust-constr") or (constraints and method not in ("sqp","trust-constr")):
        raise ValueError("Solver incompatible with IR capabilities")
    if method=="lbfgs" and has_bounds:
        raise ValueError("Unconstrained L-BFGS cannot preserve declared variable bounds")
    if method in ("sqp","trust-constr") and (offset>128 or sum(op.output_size for op,_,_ in constraints)>256):
        raise ValueError("This registered IR requires the bounded dense constrained path")
    it=opt.get("max_iterations",1000); tol=opt.get("gradient_tol",1e-6)
    if type(it) is not int or not 1<=it<=10000 or type(tol) not in (int,float) or not math.isfinite(tol) or tol<=0:
        raise ValueError("Invalid solver budget or tolerance")
    fields(doc["verification"],("enabled",))
    check=doc["verification"]["enabled"]
    if type(check) is not bool: raise ValueError("Expected boolean verification flag")
    p=Problem.from_variables(variables,graph.objective(obj[0]),constraints=constraints)
    for name,value in params.items(): p.set_parameter(name,value)
    return CompiledProblem(doc,p,{k:len(v) for k,v in params.items()},np.array(initial),
                           dict(method=method,max_iterations=it,gradient_tol=tol),check)


def solve_json(text):
    problem=compile_json(text)
    r=problem.solve()
    return json.dumps(dict(status=r.status,x=None if r.x is None else r.x.tolist(),objective=r.fun),allow_nan=False)
