"""Reduce the public Skull.zip projections to the PhysOpt measured example.

Pass the extracted Skull directory and the desired output .npz path.
Requires NumPy and OpenEXR (only to prepare the data).
"""
import argparse
import json
from pathlib import Path

import numpy as np
import OpenEXR


def prepare(folder, output):
    cameras = json.loads((folder / "transforms.json").read_text(encoding="utf-8"))
    if (cameras["h"], cameras["w"], len(cameras["frames"])) != (650, 922, 900):
        raise ValueError("expected the 900-view Skull acquisition from Zenodo 17879108")
    np.testing.assert_allclose([cameras["cx"], cameras["cy"]], [461, 325])
    angles, projections = [], []
    for frame in cameras["frames"][::20]:
        pose = np.array(frame["transform_matrix"])
        source = pose[:3, 3]
        angle = np.arctan2(source[1], source[0])
        radial = np.array([np.cos(angle), np.sin(angle), 0.])
        tangent = np.array([-np.sin(angle), np.cos(angle), 0.])
        np.testing.assert_allclose(source, 540 * radial, atol=1e-8, rtol=0)
        np.testing.assert_allclose(pose[:3, :3], np.column_stack((tangent, [0, 0, 1], radial)), atol=1e-8)
        with OpenEXR.File(str(folder / frame["file_path"]), separate_channels=True) as image:
            # Published Z0 is already log-transformed. Bin in transmission space.
            lines = image.channels()["Z0"].pixels
            if lines.shape != (650, 922) or not np.isfinite(lines).all():
                raise ValueError("invalid Skull projection")
            cropped = lines[5:645, 13:909][::-1].astype(np.float64)
            transmission = np.exp(-cropped).reshape(40, 16, 56, 16).mean(axis=(1, 3))
            projections.append(-np.log(transmission))
        angles.append(float(angle))
    distance = 1080.0  # A virtual detector plane that preserves focal length in pixels.
    metadata = {
        "schema_version": 1, "projection_order": "angle,v,u", "volume_order": "z,y,x",
        "length_unit": "mm", "volume_unit": "1/mm", "projection_unit": "dimensionless",
        "geometry": {"angles": angles, "source_origin": 540.0, "source_detector": distance,
                     "detector_shape": [40, 56], "detector_offset": [0., 0.],
                     "detector_spacing": [16 * distance / cameras[k] for k in ("fl_y", "fl_x")]},
        "grid": {"shape": [20, 32, 32], "spacing": [5., 5., 5.], "center": [0., 0., 0.]},
        "metadata": {"input_kind": "measured dry skull", "doi": "10.5281/zenodo.17879108",
                     "creator": "Lukas Birklein", "license": "CC-BY-4.0",
                     "view_indices": list(range(0, 900, 20)), "binning": [16, 16]},
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output, projections=np.asarray(projections, dtype="<f4"),
                        metadata_json=json.dumps(metadata))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    prepare(args.folder, args.output)
