"""Synchronous CPU/CUDA FFT operators on explicitly owned FP64 buffers."""
from contextlib import contextmanager
import hashlib
import math
import threading
import time
import numpy as np


def fast_length(n):
    if type(n) is not int or n < 1: raise ValueError("Expected a positive transform length")
    while True:
        rest = n
        for prime in (2,3,5):
            while rest % prime == 0: rest //= prime
        if rest == 1: return n
        n += 1


class ExecutionContext:
    """A device, serialized execution stream, and measured transfer boundaries."""
    def __init__(self, device="cpu", *, memory_limit=512*1024**2):
        if type(memory_limit) is not int or memory_limit <= 0: raise ValueError("Positive memory limit required")
        self.device,self.memory_limit = device,memory_limit
        self.lock = threading.RLock()
        self.timing = dict(h2d_ms=0.,compute_ms=0.,d2h_ms=0.,calls=0)
        self.stream = None
        if device == "cpu":
            self.xp = np
        elif isinstance(device,str) and device.startswith("cuda:") and device[5:].isdigit():
            try:
                import cupy as cp
            except ImportError as exc: raise RuntimeError("Install the cuda extra to select CUDA") from exc
            self.xp = cp
            self.gpu = cp.cuda.Device(int(device[5:]))
            with self.gpu: self.stream = cp.cuda.Stream(non_blocking=True)
        else:
            raise ValueError("Select cpu or cuda:<device index>")

    @contextmanager
    def scope(self):
        with self.lock:
            if self.stream is None: yield
            else:
                with self.gpu, self.stream: yield

    def run(self, array, operation):
        if not isinstance(array,np.ndarray) or array.dtype not in (np.float64,np.complex128):
            raise TypeError("Expected a host float64 or complex128 array")
        if not np.isfinite(array).all(): raise ValueError("Nonfinite FFT input")
        with self.scope():
            if self.stream is None:
                start=time.perf_counter()
                result=np.ascontiguousarray(operation(array))
                self.timing["compute_ms"] += (time.perf_counter()-start)*1000
            else:
                cp=self.xp
                events=[cp.cuda.Event() for _ in range(4)]
                events[0].record(self.stream)
                operand=cp.asarray(np.ascontiguousarray(array))
                events[1].record(self.stream)
                value=operation(operand)
                events[2].record(self.stream)
                result=cp.asnumpy(value,stream=self.stream,blocking=True)
                events[3].record(self.stream); events[3].synchronize()
                for i,key in enumerate(("h2d_ms","compute_ms","d2h_ms")):
                    self.timing[key] += cp.cuda.get_elapsed_time(events[i],events[i+1])
            self.timing["calls"]+=1
            if not np.isfinite(result).all(): raise FloatingPointError("Nonfinite FFT output")
            return result


class FFTBank:
    """Cropped linear convolutions sharing one input FFT. Adjoint sums mode contributions."""
    def __init__(self, shape, kernels, context=None):
        self.context=context or ExecutionContext()
        self.shape=tuple(shape)
        if len(self.shape)!=2 or any(type(i) is not int or i<=0 for i in self.shape):
            raise ValueError("Expected two positive integer image dimensions")
        k=np.asarray(kernels,dtype=np.complex128)
        if k.ndim!=3 or min(k.shape)<1 or not np.isfinite(k).all(): raise ValueError("Invalid mode kernels")
        self.count=k.shape[0]
        self.padded=tuple(fast_length(n+h-1) for n,h in zip(self.shape,k.shape[1:]))
        self.crop=tuple(slice(h//2,h//2+n) for h,n in zip(k.shape[1:],self.shape))
        self.workspace_bytes=self.count*math.prod(self.padded)*16
        if 8*self.workspace_bytes>self.context.memory_limit: raise MemoryError("FFT workspace budget exceeded")
        self.version=hashlib.sha256(k.tobytes()).hexdigest()
        with self.context.scope():
            xp=self.context.xp
            self.transfer=xp.fft.fft2(xp.asarray(k),s=self.padded,axes=(-2,-1))
            self.adjoint_transfer=self.transfer.conj()
            self.workspace=xp.zeros((self.count,*self.padded),dtype=xp.complex128)
            if self.context.stream is not None: self.context.stream.synchronize()

    def forward(self, image):
        if image.shape!=self.shape: raise ValueError("Image shape does not match FFT bank")
        xp=self.context.xp
        def compute(a):
            if self.transfer is None: raise RuntimeError("FFT bank is closed")
            spectrum=xp.fft.fft2(a,s=self.padded,axes=(-2,-1))
            return xp.fft.ifft2(self.transfer*spectrum,axes=(-2,-1))[(slice(None),*self.crop)]
        return self.context.run(image,compute)

    def adjoint(self, weights):
        if weights.shape!=(self.count,*self.shape): raise ValueError("Expected one cotangent image per mode")
        xp=self.context.xp
        def compute(w):
            if self.workspace is None: raise RuntimeError("FFT bank is closed")
            self.workspace[(slice(None),*self.crop)]=w
            spectrum=xp.sum(self.adjoint_transfer*xp.fft.fft2(self.workspace,axes=(-2,-1)),axis=0)
            return xp.fft.ifft2(spectrum)[:self.shape[0],:self.shape[1]]
        return self.context.run(weights,compute)

    def close(self):
        with self.context.scope():
            self.transfer=self.adjoint_transfer=self.workspace=None

    def __enter__(self): return self
    def __exit__(self,*exc): self.close()
