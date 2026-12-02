"""Rasterize a named GDS cell on the ILT model's pixel-center grid."""
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np


REFERENCE_GDS = Path(__file__).with_name("data") / "sky130_fd_sc_hd__inv_1.gds"


def _read_verified(gdstk, path, expected):
    # The reader takes a filename. Parse the same bytes that were hashed.
    digest = hashlib.sha256()
    with TemporaryDirectory() as work:
        copy = Path(work) / "input.gds"
        with path.open("rb") as source, copy.open("wb") as dest:
            for chunk in iter(lambda: source.read(1024 * 1024), b""):
                digest.update(chunk)
                dest.write(chunk)
        actual = digest.hexdigest()
        if actual != expected.lower():
            raise ValueError(f"GDS SHA-256 mismatch for {path.name}: {actual}")
        return gdstk.read_gds(copy), actual


def rasterize(spec, side):
    try:
        import gdstk
    except ModuleNotFoundError as exc:
        if exc.name != "gdstk":
            raise
        raise RuntimeError("GDS input requires the optional physopt[gds] dependency") from exc

    path = Path(spec.get("path", REFERENCE_GDS))
    pitch = spec["pitch_um"]
    if not isinstance(side, int) or side < 1 or not np.isfinite(pitch) or pitch <= 0:
        raise ValueError("GDS grid requires a positive side and finite positive pitch_um")
    library, digest = _read_verified(gdstk, path, spec["sha256"])
    if not np.isclose(library.unit, 1e-6, rtol=1e-12, atol=0):
        raise ValueError(f"expected GDS user units of one micrometre, got {library.unit:g} m")
    cell = next((c for c in library.cells if c.name == spec["cell"]), None)
    if cell is None:
        raise ValueError(f"GDS cell {spec['cell']!r} was not found")
    layer, datatype = spec["layer"], spec["datatype"]
    if not all(type(k) is int and 0 <= k <= 65535 for k in (layer, datatype)):
        raise ValueError("GDS layer and datatype must be unsigned 16-bit integers")
    polygons = cell.get_polygons(layer=layer, datatype=datatype)
    if not polygons:
        raise ValueError(f"cell {cell.name} contains no polygons on layer {layer}, datatype {datatype}")

    bounds = np.asarray(cell.bounding_box())
    cx, cy = bounds.mean(axis=0)
    offsets = (np.arange(side) + 0.5 - side / 2) * pitch
    xs, ys = cx + offsets, cy - offsets
    xx, yy = np.meshgrid(xs, ys)
    centers = np.column_stack((xx.ravel(), yy.ravel()))
    pixels = np.asarray(gdstk.inside(centers, polygons), dtype=np.uint8).reshape(side, side)
    provenance = {
        "file": path.name, "sha256": digest, "cell": cell.name,
        "layer": layer, "datatype": datatype, "polygons": len(polygons),
        "unit_m": library.unit, "precision_m": library.precision, "reader_version": gdstk.__version__,
        "bounds_um": bounds.tolist(), "center_um": [cx, cy], "shape": [side, side],
        "pixel_00_center_um": [xs[0], ys[0]], "column_step_um": [pitch, 0], "row_step_um": [0, -pitch],
        "foreground_pixels": int(pixels.sum()), "target_sha256_u8_c": hashlib.sha256(pixels.tobytes()).hexdigest(),
    }
    if "source" in spec:
        provenance["source"] = spec["source"]
    return pixels.astype(np.float64), provenance
