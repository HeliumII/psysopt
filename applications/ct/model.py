from pathlib import Path

import numpy as np
import physopt as po

from .. import _app_kernels, common
from . import acquisition


class Reconstruction:
    def __init__(self, settings, *, acquisition_data=None, view_split=None):
        geometry, grid, data, truth, source = acquisition.load(settings) if acquisition_data is None else acquisition_data
        self.shape = acquisition.dimensions(grid["shape"], 3, "volume shape")
        self.spacing = acquisition.coordinates(grid["spacing"], 3, "voxel spacing", positive=True)
        center = acquisition.coordinates(grid["center"], 3, "volume center")
        sources, pixels = acquisition.endpoints(geometry)
        if data.shape != pixels.shape[:-1] or not np.isfinite(data).all():
            raise ValueError("projection array does not match the acquisition geometry or contains nonfinite values")
        if truth is not None and (truth.shape != self.shape or not np.isfinite(truth).all()):
            raise ValueError("reference volume does not match the reconstruction grid")
        interval = settings["holdout_every"]
        if type(interval) is not int or not 2 <= interval <= data.shape[0]:
            raise ValueError("holdout_every must leave at least one training and one held-out view")
        ids = np.arange(len(data))
        self.heldout = ids[interval-1::interval]
        self.training = np.delete(ids, self.heldout)
        if view_split is not None:
            train, held = (np.asarray(a) for a in view_split)
            if (any(a.ndim != 1 or a.dtype.kind not in "iu" or not a.size for a in (train,held))
                    or not np.array_equal(np.sort(np.r_[train,held]),ids)):
                raise ValueError("Expected a disjoint, complete split of projection views")
            self.training, self.heldout = train.copy(),held.copy()
        self.weight = settings["smooth_weight"]
        if not np.isfinite(self.weight) or self.weight < 0:
            raise ValueError("smooth_weight must be finite and nonnegative")
        self.data, self.truth, self.source = data, truth, source
        self.grid, self.geometry = grid, geometry

        def projector(views):
            src = (sources[views] - center).reshape(-1, 3)
            dst = (pixels[views] - center).reshape(-1, 3)
            return po.Operator(_app_kernels.ct_projector(self.shape, self.spacing, src, dst))

        self.op = projector(self.training)
        self.check_op = projector(self.heldout)
        self.observed = data[self.training].ravel()

    def regularizer(self, x, gradient=None):
        image = x.reshape(self.shape)
        adjoint = None if gradient is None else gradient.reshape(self.shape)
        energy = 0.
        for axis, pitch in enumerate(self.spacing):
            low, high = [slice(None)]*3, [slice(None)]*3
            low[axis], high[axis] = slice(None, -1), slice(1, None)
            diff = image[tuple(high)] - image[tuple(low)]
            scale = self.weight / (image.size * pitch**2)
            energy += 0.5 * scale * np.sum(diff**2)
            if adjoint is not None:
                adjoint[tuple(low)] -= scale * diff
                adjoint[tuple(high)] += scale * diff
        return float(energy)

    def value(self, x, params):
        r = self.op.forward(x) - self.observed
        return 0.5 * np.mean(r*r) + self.regularizer(x)

    def value_and_grad(self, x, params):
        r = self.op.forward(x) - self.observed
        grad = self.op.vjp(x, r / r.size)
        smooth = self.regularizer(x, grad)
        return 0.5 * np.mean(r*r) + smooth, grad

    def gradient(self, x, params):
        return self.value_and_grad(x, params)[1]

    def evaluate(self, x):
        prediction = np.empty_like(self.data)
        for ids, op in ((self.training, self.op), (self.heldout, self.check_op)):
            prediction[ids] = op.forward(x).reshape(len(ids), *self.data.shape[1:])
        error = prediction - self.data
        fit = float(np.mean(error[self.training]**2))
        smooth = self.regularizer(x)
        quality = {"data_term": 0.5 * fit, "smooth_term": smooth, "objective": 0.5 * fit + smooth,
                   "training_rmse": float(np.sqrt(fit)),
                   "heldout_rmse": float(np.sqrt(np.mean(error[self.heldout]**2)))}
        if self.truth is not None:
            quality["volume_rmse_per_mm"] = float(np.sqrt(np.mean((x.reshape(self.shape) - self.truth)**2)))
        return prediction, quality


def build_problem(settings, *, acquisition_data=None, view_split=None):
    cost = Reconstruction(settings,acquisition_data=acquisition_data,view_split=view_split)
    upper = float(settings["upper_attenuation"])
    start = float(settings["initial_attenuation"])
    if not np.isfinite([start,upper]).all() or not 0 <= start <= upper or upper <= 0:
        raise ValueError("initial attenuation must lie inside finite nonnegative bounds")
    x0 = np.full(cost.op.input_size, start)
    problem = po.Problem(x0, cost.value, cost.gradient, (np.zeros_like(x0), np.full_like(x0, upper)),
                         value_and_grad=cost.value_and_grad)
    return problem, cost, x0


def run(settings, output, plot):
    problem, cost, x0 = build_problem(settings)
    verified = common.verify(cost.op, problem, x0, settings["seed"], output)
    result, metrics = common.solve(problem, settings)
    common.require_solution(result, output, metrics)
    initial_prediction, initial = cost.evaluate(x0)
    prediction, final = cost.evaluate(result.x)
    arrays = {"volume": result.x.reshape(cost.shape), "initial": x0.reshape(cost.shape),
              "projections": cost.data, "initial_prediction": initial_prediction, "prediction": prediction,
              "training_views": cost.training, "heldout_views": cost.heldout}
    if cost.truth is not None:
        arrays["truth"] = cost.truth
    np.savez_compressed(output / "arrays.npz", **arrays)
    if plot:
        render(arrays, cost, output / "ct.png")
    return {"verification": verified, "solve": metrics, "joint_requests": result.joint_requests,
            "source": cost.source, "geometry": cost.geometry, "grid": cost.grid,
            "initial": initial, "final": final,
            "training_views": cost.training.tolist(), "heldout_views": cost.heldout.tolist()}


def render(arrays, cost, path):
    plt = common.pyplot()
    volume = arrays["volume"]
    view = arrays["heldout_views"][0]
    observed, predicted = arrays["projections"][view], arrays["prediction"][view]
    fig, axes = plt.subplots(2, 3, figsize=(10.6, 6.4), layout="constrained")
    center = np.asarray(cost.grid["center"])[::-1]
    half_size = np.asarray(volume.shape) * cost.spacing / 2
    limits = np.column_stack((center - half_size, center + half_size))
    axis_names = ("z", "y", "x")
    for axis, (ax, name) in enumerate(zip(axes[0], ("Axial", "Coronal", "Sagittal"))):
        image = np.take(volume, volume.shape[axis]//2, axis=axis)
        row, col = [i for i in range(3) if i != axis]
        im = ax.imshow(image, cmap="gray", origin="lower", extent=[*limits[col], *limits[row]],
                       vmin=0, vmax=max(volume.max(), np.finfo(float).eps))
        ax.set(title=name, xlabel=f"{axis_names[col]} (mm)", ylabel=f"{axis_names[row]} (mm)")
    fig.colorbar(im, ax=axes[0].tolist(), shrink=0.7, label="Attenuation (1/mm)")
    limit = max(abs(observed).max(), abs(predicted).max(), np.finfo(float).eps)
    residual = predicted - observed
    error_limit = max(abs(residual).max(), np.finfo(float).eps)
    dv, du = cost.geometry["detector_spacing"]
    for ax, image, label in zip(axes[1], (observed, predicted), ("Observed", "Reprojected")):
        ax.imshow(image, cmap="gray", origin="lower", aspect=dv/du, vmin=0, vmax=limit)
        ax.set_title(f"{label} / view {view}")
    im = axes[1, 2].imshow(residual, cmap="coolwarm", origin="lower", aspect=dv/du,
                           vmin=-error_limit, vmax=error_limit)
    axes[1, 2].set_title("Reprojection residual")
    fig.colorbar(im, ax=axes[1, 2], shrink=0.75)
    for ax in axes[1]:
        ax.set_axis_off()
    fig.savefig(path, dpi=145)
    plt.close(fig)


def main():
    common.cli("Cone-beam CT reconstruction", Path(__file__), run,
               profiles=("smoke", "benchmark", "measured"), load_config=acquisition.load_config)
