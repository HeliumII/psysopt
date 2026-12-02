"""Circular cone-beam geometry, continuous calibration phantom and projection files."""
import hashlib
import json
from pathlib import Path

import numpy as np

from .. import common


UNITS = {"schema_version": 1, "projection_order": "angle,v,u", "volume_order": "z,y,x",
         "length_unit": "mm", "volume_unit": "1/mm", "projection_unit": "dimensionless"}


def dimensions(values, size, name):
    values = np.asarray(values)
    if values.shape != (size,) or values.dtype.kind not in "iu" or np.any(values <= 0):
        raise ValueError(f"{name} requires {size} positive integers")
    return tuple(map(int, values))


def coordinates(values, size, name, *, positive=False):
    values = np.asarray(values, dtype=float)
    if values.shape != (size,) or not np.isfinite(values).all() or (positive and np.any(values <= 0)):
        raise ValueError(f"invalid {name}")
    return values


def endpoints(geometry):
    nv, nu = dimensions(geometry["detector_shape"], 2, "detector_shape")
    dv, du = coordinates(geometry["detector_spacing"], 2, "detector_spacing", positive=True)
    ov, ou = coordinates(geometry["detector_offset"], 2, "detector_offset")
    radius, distance = coordinates([geometry["source_origin"], geometry["source_detector"]],
                                   2, "source distances", positive=True)
    if distance <= radius:
        raise ValueError("detector must lie beyond the isocenter")
    angles = np.asarray(geometry["angles"], dtype=float)
    if angles.ndim != 1 or angles.size < 2 or not np.isfinite(angles).all():
        raise ValueError("expected at least two finite acquisition angles in radians")
    c, s = np.cos(angles), np.sin(angles)
    radial = np.column_stack((c, s, np.zeros_like(c)))[:, None, None, :]
    tangent = np.column_stack((-s, c, np.zeros_like(c)))[:, None, None, :]
    u = (np.arange(nu) - (nu - 1) / 2) * du + ou
    v = (np.arange(nv) - (nv - 1) / 2) * dv + ov
    centers = (radius - distance) * radial + u[None, None, :, None] * tangent
    pixels = np.broadcast_to(centers, (angles.size, nv, nu, 3)).copy()
    pixels[..., 2] += v[None, :, None]
    return np.broadcast_to(radius * radial, pixels.shape), pixels


# Center (xyz, mm), semi-axes (mm), additive attenuation (1/mm).
ELLIPSOIDS = (((0, 0, 0), (8.5, 7.0, 5.8), 0.024),
              ((-2.7, 1.4, 0.8), (2.1, 2.4, 2.7), -0.024),
              ((3.2, -1.8, -0.9), (1.7, 1.4, 2.4), 0.031))


def simulate(settings):
    shape = dimensions(settings["volume_shape"], 3, "volume_shape")
    pitch, = coordinates([settings["voxel_mm"]], 1, "voxel_mm", positive=True)
    views, = dimensions([settings["views"]], 1, "views")
    geometry = {"angles": np.linspace(0, 2*np.pi, views, endpoint=False).tolist(),
                "source_origin": 60., "source_detector": 120., "detector_offset": [0., 0.],
                "detector_shape": settings["detector_shape"], "detector_spacing": [settings["detector_pitch_mm"]]*2}
    grid = {"shape": list(shape), "spacing": [pitch]*3, "center": [0., 0., 0.]}
    sources, pixels = endpoints(geometry)
    ray = pixels - sources
    ray_length = np.linalg.norm(ray, axis=-1)
    measured = np.zeros(ray_length.shape)
    z, y, x = [pitch * (axis - (n-1)/2) for axis, n in zip(np.indices(shape), shape)]
    truth = np.zeros(shape)
    for center, axes, mu in ELLIPSOIDS:
        # Analytic chords through continuous ellipsoids, independent of the voxel projector.
        origin = (sources - center) / axes
        direction = ray / axes
        a = (direction * direction).sum(axis=-1)
        b = (origin * direction).sum(axis=-1)
        c = (origin * origin).sum(axis=-1) - 1
        root = np.sqrt(np.maximum(b*b - a*c, 0))
        near = np.clip((-b - root) / a, 0, 1)
        far = np.clip((-b + root) / a, 0, 1)
        measured += mu * ray_length * (far - near)
        # Independent voxel-average reference using 27 subvoxel centers.
        for iz, iy, ix in np.ndindex(3, 3, 3):
            inside = sum(((coord + (sub-1)*pitch/3 - mid)/scale)**2
                         for coord, sub, mid, scale in zip((x,y,z), (ix,iy,iz), center, axes)) <= 1
            truth += (mu / 27) * inside
    noise = settings["noise_std"]
    if not np.isfinite(noise) or noise < 0:
        raise ValueError("noise_std must be finite and nonnegative")
    measured += np.random.default_rng(settings["seed"]).normal(0, noise, measured.shape)
    return geometry, grid, measured, truth, {"input_kind": "analytic ellipsoids", "noise_std": noise}


def load_config(path, profile):
    settings = common.config(path, profile)
    if "scan" in settings and settings["scan"] != "bundled:skull":
        settings["scan"] = str((Path(path).resolve().parent / settings["scan"]).resolve())
    return settings


def load(settings):
    if "scan" not in settings:
        return simulate(settings)
    bundled = settings["scan"] == "bundled:skull"
    path = Path(__file__).with_name("data") / "skull.npz" if bundled else Path(settings["scan"])
    with path.open("rb") as stream:
        digest = hashlib.sha256()
        for chunk in iter(lambda: stream.read(1024*1024), b""):
            digest.update(chunk)
        checksum = digest.hexdigest()
        if "sha256" in settings and checksum != settings["sha256"].lower():
            raise ValueError("CT scan SHA-256 does not match configuration")
        stream.seek(0)
        with np.load(stream, allow_pickle=False) as scan:
            meta = json.loads(scan["metadata_json"].item())
            if any(meta.get(k) != v for k,v in UNITS.items()):
                raise ValueError("expected dimensionless log projections in (angle,v,u) and a volume in (z,y,x), mm")
            projections = np.asarray(scan["projections"], dtype=float)
            truth = np.asarray(scan["truth"], dtype=float) if "truth" in scan else None
    info = dict(meta.get("metadata", {}), file=path.name, sha256=checksum)
    return meta["geometry"], meta["grid"], projections, truth, info
