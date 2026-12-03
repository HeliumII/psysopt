from pathlib import Path

import numpy as np
import physopt as po

from .. import common
from .layout import rasterize


class Convolution:
    """Linear complex convolution, cropped about the center of an odd kernel."""
    def __init__(self, shape, kernel):
        h = np.asarray(kernel, dtype=complex)
        if h.ndim != 2 or any(k % 2 != 1 for k in h.shape) or not np.isfinite(h).all():
            raise ValueError("expected a finite two-dimensional, odd-sized complex kernel")
        self.shape = tuple(shape)
        self.padded = tuple(n + k - 1 for n, k in zip(shape, h.shape))
        self.crop = tuple(slice(k//2, k//2+n) for n, k in zip(shape, h.shape))
        self.transfer = np.fft.fft2(h, s=self.padded, axes=(0,1))

    def forward(self, image):
        spectrum = np.fft.fft2(image, s=self.padded, axes=(0,1))
        return np.fft.ifft2(self.transfer * spectrum)[self.crop]

    def adjoint(self, weight):
        # Transpose the output crop before circular correlation, then undo input padding.
        padded = np.zeros(self.padded, dtype=complex)
        padded[self.crop] = weight
        back = np.fft.ifft2(self.transfer.conj() * np.fft.fft2(padded))
        return back[:self.shape[0], :self.shape[1]]


class Imaging:
    def __init__(self, shape, kernels, weights, slope, threshold, backend="cpu"):
        if len(kernels) != len(weights) or not len(kernels) or not np.all(np.isfinite(weights)) or np.any(np.asarray(weights)<0):
            raise ValueError("one finite nonnegative weight per mode required")
        if not np.isfinite([slope, threshold]).all() or slope <= 0:
            raise ValueError("finite threshold and positive resist slope required")
        self.shape, self.slope, self.threshold = shape, slope, threshold
        self.modes = [(float(w), Convolution(shape,h)) for w,h in zip(weights,kernels)]
        self.bank = None
        if backend != "reference":
            from physopt.backends import ExecutionContext, FFTBank
            ctx = ExecutionContext(backend)
            if len({np.shape(h) for h in kernels}) == 1:
                self.bank = FFTBank(shape,kernels,ctx)
            elif backend != "cpu":
                raise ValueError("CUDA imaging currently requires equal kernel shapes")

    def fields(self, mask):
        if self.bank is not None:
            return self.bank.forward(mask.reshape(self.shape))
        return [k.forward(mask.reshape(self.shape)) for _,k in self.modes]

    def images(self, fields):
        intensity = sum(w * np.abs(field)**2 for (w,_),field in zip(self.modes,fields))
        z = self.slope*(intensity-self.threshold)
        resist = np.exp(-np.logaddexp(0., -z))
        return intensity, resist

    def intensity_jvp(self, fields, direction):
        delta = self.fields(direction)
        return sum(2*w*(field.conj()*v).real for (w,_),field,v in zip(self.modes, fields, delta))

    def intensity_vjp(self, fields, weight):
        if self.bank is not None:
            return self.bank.adjoint(np.stack([2*w*weight*f for (w,_),f in zip(self.modes,fields)])).real
        return sum(2*w*k.adjoint(weight*field).real for (w,k),field in zip(self.modes, fields))

    def forward(self, mask):
        return self.images(self.fields(mask))[1].flatten()

    def jvp(self, mask, direction):
        fields = self.fields(mask)
        _, z = self.images(fields)
        return (self.slope*z*(1-z)*self.intensity_jvp(fields,direction)).flatten()

    def vjp(self, mask, weight):
        fields = self.fields(mask)
        _, z = self.images(fields)
        return self.intensity_vjp(fields, self.slope*z*(1-z)*weight.reshape(self.shape)).flatten()

    def operator(self):
        n = int(np.prod(self.shape))
        return po.CallbackOperator(n,n,lambda x,p: self.forward(x),lambda x,p,v: self.jvp(x,v),
                                   lambda x,p,w: self.vjp(x,w))


def pattern(n):
    if n < 8:
        raise ValueError("target pattern needs at least 8 pixels per axis")
    y,x = np.mgrid[:n,:n]
    # A corner and a separate line, at constant fractions of the field of view.
    corner = ((x>=n*.16) & (x<n*.30) & (y>=n*.18) & (y<n*.77))
    corner |= ((x>=n*.16) & (x<n*.61) & (y>=n*.64) & (y<n*.77))
    line = (x>=n*.67) & (x<n*.81) & (y>=n*.20) & (y<n*.81)
    return (corner | line).astype(float)


class MaskObjective:
    def __init__(self, imaging, target, smooth, binary, *, layout=None):
        if not np.isfinite([smooth,binary]).all() or min(smooth,binary) < 0:
            raise ValueError("mask regularization weights must be finite and nonnegative")
        self.imaging, self.target = imaging, target
        self.smooth, self.binary = smooth, binary
        self.layout = layout

    def terms(self, mask, resist):
        image = mask.reshape(self.target.shape)
        dx, dy = np.diff(image,axis=1), np.diff(image,axis=0)
        return {"pattern": float(np.sum((resist-self.target)**2)),
                "smoothness": float(self.smooth*(np.sum(dx*dx)+np.sum(dy*dy))),
                "binarization": float(self.binary*np.sum(mask*(1-mask)))}

    def _fields_and_resist(self, mask):
        fields = self.imaging.fields(mask)
        _, resist = self.imaging.images(fields)
        return fields, resist

    def _gradient(self, mask, fields, z):
        image = mask.reshape(self.target.shape)
        g = self.imaging.intensity_vjp(fields, 2*(z-self.target)*self.imaging.slope*z*(1-z))
        dx, dy = 2*self.smooth*np.diff(image,axis=1), 2*self.smooth*np.diff(image,axis=0)
        g[:,:-1] -= dx
        g[:,1:] += dx
        g[:-1,:] -= dy
        g[1:,:] += dy
        return g.flatten() + self.binary*(1-2*mask)

    def value(self, mask, params):
        _, resist = self._fields_and_resist(mask)
        return sum(self.terms(mask, resist).values())

    def gradient(self, mask, params):
        fields, resist = self._fields_and_resist(mask)
        return self._gradient(mask, fields, resist)

    def value_and_grad(self, mask, params):
        fields, resist = self._fields_and_resist(mask)
        return sum(self.terms(mask, resist).values()), self._gradient(mask, fields, resist)


def build_problem(s):
    if not 0 <= s["mask_threshold"] <= 1:
        raise ValueError("mask threshold must be in [0, 1]")
    if "layout" in s:
        target, layout = rasterize(s["layout"], s["side"])
    else:
        target, layout = pattern(s["side"]), None
    kernels = [np.asarray(h["real"])+1j*np.asarray(h["imag"]) for h in s["modes"]]
    imaging = Imaging(target.shape, kernels, s["weights"], s["slope"], s["intensity_threshold"],s.get("backend","cpu"))
    initial = (0.25 + 0.45*target).flatten()
    cost = MaskObjective(imaging, target, s["smooth_weight"], s["binary_weight"], layout=layout)
    p = po.Problem(initial, cost.value, cost.gradient, (np.zeros_like(initial), np.ones_like(initial)),
                   value_and_grad=cost.value_and_grad)
    return p,cost,initial


def run(s, output, plot):
    p, cost, x0 = build_problem(s)
    verified = common.verify(cost.imaging.operator(),p,x0,s["seed"],output)
    result, metrics = common.solve(p,s)
    common.require_solution(result,output,metrics)
    masks = {"initial": x0, "continuous": result.x, "binary": (result.x >= s["mask_threshold"]).astype(float)}
    arrays = {"target": cost.target}
    quality = {}
    for label, mask in masks.items():
        intensity, resist = cost.imaging.images(cost.imaging.fields(mask))
        arrays.update({label+"_mask": mask.reshape(cost.target.shape), label+"_aerial": intensity, label+"_resist": resist})
        terms = cost.terms(mask,resist)
        quality[label] = {"terms": terms, "objective": sum(terms.values()),
                          "resist_rmse": float(np.sqrt(terms["pattern"]/mask.size))}
    np.savez_compressed(output / "arrays.npz", **arrays)
    if plot:
        title = cost.layout["cell"] if cost.layout is not None else "Synthetic inverse lithography"
        render(arrays, output / "ilt.png", len(cost.imaging.modes), title=title)
    summary = {"verification": verified, "solve": metrics, "designs": quality}
    if cost.layout is not None:
        summary.update(layout=cost.layout, imaging_model="synthetic optical modes and simulated resist")
    return summary


def render(data, path, mode_count, *, title="Synthetic inverse lithography"):
    plt = common.pyplot()
    fig, axs = plt.subplots(2, 4, figsize=(10.5, 5.2), layout="constrained")
    for ax, key, label in zip(axs.flat,
            ("target","initial_mask","continuous_mask","binary_mask",
             "initial_resist","continuous_aerial","continuous_resist","binary_resist"),
            ("Target","Initial mask","Optimized mask","Thresholded mask",
             "Initial resist","Aerial intensity","Continuous resist","Resist after threshold")):
        im = ax.imshow(data[key],cmap="magma" if key=="continuous_aerial" else "gray",
                       vmin=0,vmax=None if key=="continuous_aerial" else 1)
        ax.set_title(label)
        ax.set_axis_off()
        if key=="continuous_aerial":
            fig.colorbar(im,ax=ax,shrink=.7)
    fig.suptitle(f"{title} · {mode_count} simulated optical modes")
    fig.savefig(path,dpi=150)
    plt.close(fig)


def load_config(path, profile):
    settings = common.config(path, profile)
    layout = settings.get("layout")
    if layout is not None and "path" in layout:
        layout["path"] = str((path.parent / layout["path"]).resolve())
    return settings


def main():
    common.cli("Inverse lithography with simulated optics", Path(__file__), run,
               profiles=("smoke", "benchmark", "sky130"), load_config=load_config)
