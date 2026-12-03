# PhysOpt

PhysOpt is a C++17 framework for physics-based optimization with C and Python interfaces. It operates on double-precision CPU vectors. You can represent a forward model as a matrix-free operator, check its derivatives and adjoint, and solve unconstrained or box-constrained problems.

## Start with Python

From the source directory, install PhysOpt with Python 3.10 or later and run the bounded quadratic example. Building from source requires a C++17 compiler and CMake 3.24 or later.

```sh
python -m pip install .
python examples/python/bounded_quadratic.py
```

The example passes a NumPy objective, its gradient, and bounds to `physopt.minimize`. The solution is `[2, 0]` and the objective value is `3`.

## Application examples

| Example | What it does | Run from the source directory |
| --- | --- | --- |
| CT reconstruction | Reconstructs a 3D attenuation volume from measured cone-beam projections of a skull phantom. It fits 36 views and evaluates reprojection error on 9 held-out views. | `physopt-ct --profile measured --output out/ct` |
| Inverse lithography | Optimizes a mask against a target pattern using an optical imaging model. | `physopt-ilt --output out/ilt` |
| Model predictive control | Optimizes a bounded cart-force sequence and simulates the cart-pole in closed loop. | `physopt-mpc --output out/mpc` |

Each command writes its configuration, numerical results, and a JSON summary to its output directory. The models and bundled inputs are in [applications](applications). Small C, C++, and Python programs are in [examples](examples).

To run the lithography example on the bundled SKY130 inverter layout and render the result, install the layout and plotting extras.

```sh
python -m pip install ".[gds,plots]"
physopt-ilt --profile sky130 --plot --output out/sky130
```

## Build the native examples

The default build uses a C++17 compiler for the core and a C11 compiler for the C example. CMake looks for Eigen 3.4.0 and downloads the pinned source if needed. The L-BFGS and L-BFGS-B adapters use LBFGS++ 0.3.0, which CMake downloads by default.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release --parallel
```

Run the convolution example and the C interface example with a single-configuration generator on Linux.

```sh
./build/physopt_example
./build/interfaces/c_api/physopt_c_example
```

With a Visual Studio generator on Windows, run the corresponding Release executables in PowerShell.

```powershell
.\build\Release\physopt_example.exe
.\build\interfaces\c_api\Release\physopt_c_example.exe
```

## License

PhysOpt is distributed under the Apache License 2.0. The bundled example data and third-party components carry their respective licenses. [Project license](LICENSE) and [third-party notices](licenses/THIRD_PARTY.md).

## Hard constraints

Use `physopt.solve(problem, "sqp")` to solve a small smooth problem with equality or interval constraints. The result reports stationarity, primal and dual feasibility, and complementarity. Install the optional sparse backend to compare the native solver with SciPy and run the material, mask-area and multiple-shooting examples.

```sh
python -m pip install ".[constrained]"
python examples/python/hard_constraints.py
```

## FFT backends

The inverse-lithography model shares FFTs across optical modes on the CPU. To run the same FP64 convolution and its adjoint on an NVIDIA GPU, install `.[cuda]` with compatible CUDA 13 libraries and run `python examples/python/fft_backend.py --device cuda:0`. Host-to-device and device-to-host transfers are explicit. The optimization solver runs on the CPU.
