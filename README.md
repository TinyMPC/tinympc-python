# TinyMPC Python Interface

Use [TinyMPC](https://tinympc.org/) to solve model predictive control problems in Python and generate standalone C++ solvers.

## Install from PyPI

The package requires Python 3.7 or newer. We recommend Python 3.10 or 3.11 on macOS or Linux for the examples. The package builds from source, so install a C++17 compiler and CMake 3.18 or newer first. Run the following command in a virtual environment.

```bash
python -m pip install --upgrade tinympc
```

Continue with [Solve a problem](https://github.com/TinyMPC/tinympc-python#solve-a-problem) to try the solver.

### Upgrading to 1.0.0

Saved solutions now keep their values across later calls to `solve()`. Regenerate existing Python extensions in a fresh directory to get this behavior. If you are upgrading from 0.0.8 or earlier, also compare your control trajectories because 0.0.9 corrected the rho weighting. See the [release notes](https://github.com/TinyMPC/tinympc-python/releases) for details.

## Install from source

To run the examples and tests, clone the repository with its pinned C++ solver and install the example dependencies in a separate environment.

```bash
git clone --recurse-submodules https://github.com/TinyMPC/tinympc-python.git
cd tinympc-python
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[examples]"
python -m pip check
```

If you already cloned the repository, run `git submodule update --init --recursive` from the repository root before installing. Repeat the editable install after changing the C++ sources or switching the pinned revision. Use `python -m pip install -e .` if you only need the solver.

## Run the examples

Run each command from the repository root with the virtual environment active. Close each plot to continue. For a headless session, set `MPLBACKEND=Agg`.

```bash
python examples/cartpole_example_one_solve.py
python examples/cartpole_example_mpc.py
python examples/cartpole_example_mpc_reference_constrained.py
python examples/cartpole_example_code_generation.py
python examples/test_generated_code.py
python examples/quadrotor_hover_code_generation.py
python examples/rocket_landing_constraints.py
```

The cartpole generator builds `out/cartpole`. The generated-code demo builds that project and runs a 1,000-step simulation. The hover generator writes `out/quadrotor`. The landing example checks the simulated state and control against the bounds and cone constraints at each step.

Open [the interactive quadrotor notebook](https://github.com/TinyMPC/tinympc-python/blob/main/examples/interactive_quadrotor_ext.ipynb) in a Jupyter client, select the `.venv` Python kernel, and run all cells in order. The examples extra installs the kernel and the plotting and differentiation dependencies.

## Solve a problem

Run the Python snippets in order in the same session. The first example solves a double integrator problem.

```python
import numpy as np
import tinympc

A = np.array([[1.0, 0.1], [0.0, 1.0]])
B = np.array([[0.005], [0.1]])
Q = np.diag([10.0, 1.0])
R = np.array([[0.2]])
N = 20

solver = tinympc.TinyMPC()
solver.setup(A, B, Q, R, N, rho=1.0, verbose=False)

x0 = np.array([0.2, -0.05])
x_ref = np.zeros((A.shape[0], N))
u_ref = np.zeros((B.shape[1], N-1))

solver.set_x0(x0)
solver.set_x_ref(x_ref)
solver.set_u_ref(u_ref)

solution = solver.solve()
if not solver.is_solved():
    raise RuntimeError("TinyMPC did not converge")
u0 = solution["controls"]         # first control (nu,)
X = solution["states_all"]       # N x nx
U = solution["controls_all"]     # (N-1) x nu
```

Each call to `solve()` returns independent NumPy arrays. You can save a result without calling `.copy()`. Later solves leave it unchanged, and editing `controls` leaves `controls_all` unchanged.

### Code generation

The package supplies pybind11 and the pinned C++ sources. Code generation builds the `tinympcgen` extension locally without downloading dependencies.

```python
solver = tinympc.TinyMPC()
solver.setup(A, B, Q, R, N, rho=1.0)

# Optional: bounds
u_min, u_max = np.array([-0.5]), np.array([0.5])
solver.set_bound_constraints(None, None, u_min, u_max)

solver.codegen("out/quickstart")  # generates C++ sources into ./out/quickstart
```

Start a new Python process in `out/quickstart` to import `tinympcgen`. Restart Python when switching generated projects because each uses the same module name.

Run the shell commands below from the repository root. The generated folder contains the same solver sources and Eigen headers used by the wrapper. Keep the folder together when moving it. Build and run the standalone example with CMake 3.15+ and a C++17 compiler.

```bash
cmake -S out/quickstart -B out/quickstart/build -DCMAKE_BUILD_TYPE=Release
cmake --build out/quickstart/build
./out/quickstart/build/tiny_codegen_example
```

The example starts with zero initial state and references. Set these inputs again in your application before solving.

### Adaptive rho

TinyMPC uses fixed rho by default. To enable adaptive rho, pass the option below during setup. The solver computes sensitivities on the first adaptive solve, including in generated code.

```python
solver = tinympc.TinyMPC()
solver.setup(A, B, Q, R, N, rho=1.0, adaptive_rho=True)
solver.codegen("out/adaptive")
```

By default, rho stays between 0.7 and 1.2 times the base rho. For example, a base of 85 gives a range of 59.5 to 102. Set positive `adaptive_rho_min` and `adaptive_rho_max` values to use absolute limits.

The default Taylor update approximates the cache. It can change the controls even when the solver reports convergence. To check the approximation on your problem, add `adaptive_rho_recache=True` to the setup call and compare the trajectory with exact cache recomputation. After calling `solve()`, check `solver.is_solved()` or `tinympcgen.is_solved()` before using the trajectory.

## API reference

| Method | Purpose |
| --- | --- |
| `setup(A, B, Q, R, N, ...)` | Create the solver. Optional arguments include `rho`, `fdyn` and solver settings. |
| `set_x0(x0)`, `set_x_ref(x_ref)`, `set_u_ref(u_ref)` | Set the current state and the state and input references. |
| `set_bound_constraints(x_min, x_max, u_min, u_max)` | Use arrays of shape `(nx, N)` or `(nu, N-1)`. A vector repeats across the horizon. Pass `None` for an unspecified bound. |
| `set_linear_constraints(Alin_x, blin_x, Alin_u, blin_u)` | Add state and input inequalities. |
| `set_equality_constraints(Aeq_x, beq_x, Aeq_u, beq_u)` | Represent equalities with paired inequalities. |
| `set_cone_constraints(Acu, qcu, cu, Acx, qcx, cx)` | Set input cones first, then state cones. See the landing example. |
| `update_settings(**settings)` | Change solver settings such as `max_iter` and `abs_pri_tol`. |
| `solve()`, `is_solved()` | Return the trajectory dictionary and check convergence, respectively. |
| `codegen_with_sensitivity(output_dir, dK, dP, dC1, dC2)` | Generate with precomputed sensitivities. |

## Run tests

```bash
python tests/test_cache.py
python tests/test_settings.py
python -m unittest discover -v -s tests -p 'test_*codegen*.py'
```
