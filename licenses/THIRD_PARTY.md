# Third-party components

| Component | Role in PhysOpt | Source and upstream notices |
| --- | --- | --- |
| Eigen 3.4.0 | C++ vectors and numerical operations. Its unmodified headers are compiled into native binaries. | [Upstream source for this version](https://gitlab.com/libeigen/eigen/-/tree/3.4.0). The [upstream licensing overview](Eigen-3.4.0-README.txt) describes MPL-2.0 and file-specific terms. The accompanying Eigen license files reproduce the notices shipped in its source archive. |
| LBFGS++ 0.3.0 | Optional L-BFGS and L-BFGS-B implementations, enabled by default. | [Upstream source](https://github.com/yixuan/LBFGSpp/tree/v0.3.0) · [MIT notice](LBFGSpp-MIT.txt) |
| pybind11 3.0.1 | Header-only bindings compiled into the Python extensions. | [Upstream source](https://github.com/pybind/pybind11/tree/v3.0.1) · [BSD-3-Clause notice](pybind11-BSD.txt) |
| NumPy (tested with 2.2.6) | Independently installed SDK dependency for arrays, FFTs and numerical references. | [Upstream license and bundled component notices](https://numpy.org/doc/2.2/license.html) |
| Matplotlib 3.10.7 | Independently installed optional `plots` extra for research figures. | [Upstream license and third-party notices](https://matplotlib.org/3.10.7/project/license.html) |
| gdstk 0.9.61 | Independently installed optional `gds` extra for reading and sampling GDS layouts. | [Upstream source and Boost Software License 1.0](https://github.com/heitzmann/gdstk/tree/v0.9.61) |
| SKY130 HD inverter GDS | The wheel includes the unmodified `sky130_fd_sc_hd__inv_1.gds` from the SkyWater-provided high-density standard cell library. PhysOpt generates its sampled target and simulated images. | [Pinned source](https://github.com/google/skywater-pdk-libs-sky130_fd_sc_hd/blob/ac7fb61f06e6470b94e8afdf7c25268f62fbd7b1/cells/inv/sky130_fd_sc_hd__inv_1.gds) · [Apache-2.0 license](https://github.com/google/skywater-pdk-libs-sky130_fd_sc_hd/blob/ac7fb61f06e6470b94e8afdf7c25268f62fbd7b1/LICENSE) |
| Measured CT projections | Lukas Birklein (Johannes Gutenberg University Mainz), *CBCT projection images of phantoms*, Zenodo, 2025. Data collectors Ralf Schulze, Elmar Schömer and Ulrich Schwanecke. The bundled `applications/ct/data/skull.npz` uses 45 views from the Skull acquisition. PhysOpt cropped and flipped rows and binned 16×16 pixels in transmission space. The data and adaptations are distributed under CC BY 4.0. | [Dataset and attribution](https://doi.org/10.5281/zenodo.17879108) · [Creative Commons Attribution 4.0 International](https://creativecommons.org/licenses/by/4.0/) |

The build pins the Eigen and LBFGS++ archive checksums. [Eigen configuration](../cmake/Dependencies.cmake) · [LBFGS++ configuration](../cmake/LBFGS.cmake)

The Python wheel declares NumPy, with optional Matplotlib and gdstk distributions installed through pip. Anyone redistributing those packages should retain the upstream copyright, license and bundled notices from the corresponding distributions.

PhysOpt’s original implementation is licensed under the Apache License, Version 2.0 (SPDX `Apache-2.0`). See the [project license](../LICENSE).

The optional constrained solver installs SciPy 1.15.3 separately. Its sparse linear algebra and trust-region solver run on the CPU. [SciPy license and bundled components](https://github.com/scipy/scipy/blob/v1.15.3/LICENSE.txt)

The optional CUDA FFT backend uses CuPy 13.6.0 (MIT) and the installed NVIDIA CUDA libraries. These are separate installations. [CuPy license](https://github.com/cupy/cupy/blob/v13.6.0/LICENSE)

The optional `neural` extra installs a separate inference and differentiation runtime. Its distribution includes its license and third-party notices in the `.dist-info/licenses/` directory. The MATLAB gateway links a user-installed MATLAB runtime. [Optional Python dependencies](../pyproject.toml)
