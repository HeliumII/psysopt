"""Frozen external CPU float64 neural operators with derivatives in input space."""
import copy
import hashlib
import json
import math
import threading
import numpy as np
from . import CallbackOperator


def _shape(shape):
    shape=tuple(shape)
    if not shape or len(shape)>4 or any(type(n) is not int or n<1 for n in shape) or math.prod(shape)>65536:
        raise ValueError("Invalid neural operator shape")
    return shape


class NeuralOperator(CallbackOperator):
    """Freeze a CPU float64 inference module and expose derivatives of its inputs."""
    def __init__(self,module,input_shape,output_shape,*,center=None,scale=None,jvp=True,vjp=True,model_id=None):
        import torch
        if not isinstance(module, torch.nn.Module):
            raise TypeError("Expected an nn.Module from the optional neural runtime")
        if any(t.is_complex() for t in (*module.parameters(), *module.buffers())):
            raise TypeError("NeuralOperator expects real model parameters and buffers")
        self.input_shape,self.output_shape=_shape(input_shape),_shape(output_shape)
        n,m=math.prod(self.input_shape),math.prod(self.output_shape)
        model=copy.deepcopy(module).to(device="cpu",dtype=torch.float64).eval()
        model.requires_grad_(False)
        def norm(values,default):
            a=np.full(n,default) if values is None else np.array(values,dtype=float,copy=True)
            if a.shape!=(n,) or not np.isfinite(a).all(): raise ValueError("Invalid normalization")
            return torch.tensor(a,dtype=torch.float64).reshape(self.input_shape)
        bias,units=norm(center,0.),norm(scale,1.)
        if torch.any(units<=0): raise ValueError("Normalization scales must be positive")
        h=hashlib.sha256()
        h.update(json.dumps([model_id or type(model).__qualname__,repr(model),self.input_shape,self.output_shape]).encode())
        for name,t in [*model.state_dict().items(),("input center",bias),("input scale",units)]:
            h.update(name.encode()); h.update(str((t.dtype,tuple(t.shape))).encode()); h.update(t.detach().contiguous().numpy().tobytes())
        self.version=h.hexdigest()
        self._lock=threading.RLock()
        tensors=tuple(model.parameters())+tuple(model.buffers())
        versions=tuple(t._version for t in tensors)
        def invoke(t):
            y=model((t-bias)/units)
            if not isinstance(y,torch.Tensor) or y.device.type!="cpu" or y.dtype!=torch.float64 or tuple(y.shape)!=self.output_shape:
                raise ValueError("Unexpected external model output dtype, device or shape")
            return y
        def evaluate(x,mode,seed=None):
            with self._lock,torch.random.fork_rng(devices=[]):
                before=torch.random.get_rng_state()
                t=torch.tensor(np.asarray(x),dtype=torch.float64).reshape(self.input_shape)
                if mode=="forward":
                    with torch.no_grad(): result=invoke(t)
                elif mode=="jvp":
                    d=torch.tensor(seed,dtype=torch.float64).reshape(self.input_shape)
                    _,result=torch.func.jvp(invoke,(t,),(d,))
                else:
                    t.requires_grad_(True); y=invoke(t)
                    w=torch.tensor(seed,dtype=torch.float64).reshape(self.output_shape)
                    result,=torch.autograd.grad(y,t,grad_outputs=w)
                if tuple(param._version for param in tensors)!=versions or not torch.equal(before,torch.random.get_rng_state()):
                    raise RuntimeError("External model changed a frozen tensor or used randomness during inference")
                a=result.detach().reshape(-1).numpy().copy()
                if not np.isfinite(a).all(): raise FloatingPointError("Nonfinite external model output")
                return a
        def batch(values):
            if (not isinstance(values,np.ndarray) or values.dtype!=np.float64 or values.ndim!=2
                    or values.shape[1]!=n or not np.isfinite(values).all() or not 0<values.size<=4_000_000):
                raise ValueError("Expected a finite float64 batch with one flattened input per row")
            with self._lock,torch.random.fork_rng(devices=[]),torch.no_grad():
                state=torch.random.get_rng_state()
                t=torch.tensor(values,dtype=torch.float64).reshape((-1,*self.input_shape))
                y=torch.vmap(invoke)(t)
                if tuple(param._version for param in tensors)!=versions or not torch.equal(state,torch.random.get_rng_state()):
                    raise RuntimeError("External model changed during batched inference")
                out=y.reshape(len(values),m).numpy().copy()
                if not np.isfinite(out).all(): raise FloatingPointError("Nonfinite external model output")
                return out
        self.forward_batch=batch
        super().__init__(n,m,lambda x,p:evaluate(x,"forward"),
                         (lambda x,p,d:evaluate(x,"jvp",d)) if jvp else None,
                         (lambda x,p,w:evaluate(x,"vjp",w)) if vjp else None)
