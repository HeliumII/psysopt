"""Evaluate a convolution bank on an explicitly selected device."""
import argparse
import numpy as np
from physopt.backends import ExecutionContext, FFTBank


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--device",default="cpu")
    args=parser.parse_args()
    rng=np.random.default_rng(42)
    ctx=ExecutionContext(args.device)
    with FFTBank((32,48),rng.normal(size=(2,3,4)),ctx) as op:
        x=rng.normal(size=op.shape)
        w=rng.normal(size=(2,*op.shape))
        error=abs(np.vdot(op.forward(x),w)-np.vdot(x,op.adjoint(w)))
        print(args.device,"adjoint inner-product error",error,ctx.timing)
        if error>1e-9: raise RuntimeError("Adjoint check failed")
