# PhysOpt

PhysOpt is an operator-based framework for constrained optimization and inverse problems in physical systems, with built-in derivative verification and adjoint computation.

The C++17 core works with double-precision CPU vectors and provides C and Python interfaces. You can define a matrix-free forward model, check its derivatives, and solve problems with variable bounds, equalities, or inequalities.

In the [CT reconstruction example](applications/ct/model.py), the forward operator predicts projections from a candidate volume. Its adjoint maps the difference between predicted and measured projections back to the voxels. The solver uses this information to update the volume while keeping each attenuation coefficient within its bounds.

## Start with Python

This source snapshot is version 1.0.0rc1. The Python package uses the same release identifier, the C ABI is 0.1, and the optimization IR is 0.1.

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

## Declarative problems and workflows

Edit the bounds or target in [the quadratic configuration](examples/configs/bounded_quadratic.json) and solve the registered graph without writing a derivative.

```python
from pathlib import Path
from physopt.ir import compile_json

problem = compile_json(Path("examples/configs/bounded_quadratic.json").read_text())
result = problem.solve()
print(result.x, result.fun)
```

Run `python examples/workflows/run.py ct --profile measured --output out/ct-flow` for a stage-by-stage reconstruction and independent held-out reprojection. The same command accepts `ilt` and `mpc` with `--profile smoke`. To change the model settings, pass a JSON configuration with `--config`.

To build the optional MATLAB interface, configure CMake with `-DPHYSOPT_BUILD_MATLAB=ON` and `-DMatlab_ROOT_DIR=<installation>`, then build the target `physopt_mex`. In MATLAB, add `interfaces/matlab` and the directory containing the built MEX file to the path, then run [the column-vector example](examples/matlab/bounded_quadratic.m). The optional `physopt.solveIR` wrapper uses the Python SDK selected by MATLAB's `pyenv`.

## Learned models and planning

`physopt.neural.NeuralOperator` wraps a frozen CPU float64 model from the optional `neural` backend. It evaluates the model and computes Jacobian-vector and transpose-Jacobian-vector products with respect to its inputs. The simulation example trains independent and residual transition models on synthetic cart-pole trajectories and compares their bounded control sequences with a nominal analytic model. The recorded results include held-out prediction error, control costs, deadline misses, input violations and model hashes.

```sh
python examples/python/cem_quadratic.py
python -m pip install ".[neural]"
physopt-world-model --seed 42 --output out/world
```

```mermaid
flowchart LR
    Model[Analytic or frozen neural operator] --> Problem
    IR[Registered JSON graph] --> Problem
    Problem --> Verify[Derivative checks]
    Problem --> Solve[Box or constrained solver]
    Problem --> Plan[Bounded CEM]
    Solve --> Workflow[Research workflow]
    Plan --> Workflow
```

| Component | Release candidate coverage |
| --- | --- |
| Windows x64 C++, C ABI and Python | Release builds and installed-package examples verified on CPython 3.10 |
| CUDA FFT | FP64 forward and adjoint verified on an RTX 2060 SUPER with CuPy 13.6.0 |
| MATLAB | Synchronous callbacks, gradient verification and IR verified on R2025b for Windows |
| Optional neural interface | Forward evaluation and input derivatives verified for frozen CPU float64 models on Windows x64 |
| Linux | Build and runtime verification pending for this candidate |

For a reproducible CPU/GPU comparison, use identical ILT settings and set `backend` to `reference`, `cpu`, or `cuda:0` in the application configuration. The world-model command above fixes the data split, seed, planner budget and simulated plant. These applications are research examples.
