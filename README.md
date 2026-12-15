# TinyMPC Python Interface

Python wrapper for [TinyMPC](https://tinympc.org/). Provides MPC setup/solve and code generation with the C++ core. Tested on Linux/macOS.

## Installation

```bash
pip install tinympc
```

For development:
```bash
git clone --recurse-submodules https://github.com/TinyMPC/tinympc-python.git
cd tinympc-python
pip install -e .
```
If you cloned without submodules:
```bash
git submodule update --init --recursive
```

## Examples

See `examples/` for end-to-end scripts:

- cartpole_example_one_solve.py – single solve
- cartpole_example_mpc.py – MPC loop
- cartpole_example_mpc_reference_constrained.py – reference tracking + constraints
- cartpole_example_code_generation.py – codegen for cartpole
- quadrotor_hover_code_generation.py – codegen for quadrotor (requires `pip install autograd`)
- rocket_landing_constraints.py – SOC + bounds example

## Usage

### Basic MPC workflow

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

solution = solver.solve()  # dict
u0 = solution["controls"]         # first control (nu,)
X = solution["states_all"]       # N x nx
U = solution["controls_all"]     # (N-1) x nu
```

### Code generation

Install CMake 3.15+ and a C++17 compiler first. The Python package supplies pybind11 and the pinned C++ sources. Code generation builds the `tinympcgen` extension locally without downloading dependencies.

```python
solver = tinympc.TinyMPC()
solver.setup(A, B, Q, R, N, rho=1.0)

# Optional: bounds
u_min, u_max = np.array([-0.5]), np.array([0.5])
solver.set_bound_constraints(None, None, u_min, u_max)

solver.codegen("out")  # generates C++ sources into ./out
```

Start a new Python process in `out` to import `tinympcgen`. Restart Python when switching generated projects because each uses the same module name.

The generated folder contains the same solver sources and Eigen headers used by the wrapper. Keep the folder together when moving it. Build and run the standalone example with CMake 3.15+ and a C++17 compiler.

```bash
cmake -S out -B out/build -DCMAKE_BUILD_TYPE=Release
cmake --build out/build
./out/build/tiny_codegen_example
```

The example starts with zero initial state and references. Set these inputs again in your application before solving. When upgrading from an earlier version, generate into a fresh folder and compare the control trajectory before deployment. The corrected rho weighting can change the result.

### Adaptive rho

TinyMPC uses fixed rho by default. To enable adaptive rho, pass the option below during setup. The solver computes sensitivities on the first adaptive solve, including in generated code.

```python
solver = tinympc.TinyMPC()
solver.setup(A, B, Q, R, N, rho=1.0, adaptive_rho=True)
solver.codegen("out")
```

By default, rho stays between 0.7 and 1.2 times the base rho. For example, a base of 85 gives a range of 59.5 to 102. Set positive `adaptive_rho_min` and `adaptive_rho_max` values to use absolute limits.

The default Taylor update approximates the cache. It can change the controls even when the solver reports convergence. To check the approximation on your problem, add `adaptive_rho_recache=True` to the setup call and compare the trajectory with exact cache recomputation. After calling `solve()`, check `solver.is_solved()` or `tinympcgen.is_solved()` before using the trajectory.

## Constraints API

You can pass bounds to `setup` or use dedicated constraint setters. Each call auto-enables the corresponding flags.

```python
# Bounds (box)
solver.set_bound_constraints(x_min, x_max, u_min, u_max)

# Linear inequalities
solver.set_linear_constraints(Alin_x, blin_x, Alin_u, blin_u)

# Second‑order cones (inputs first, then states)
solver.set_cone_constraints(Acu, qcu, cu, Acx, qcx, cx)

# Equality (as two inequalities)
solver.set_equality_constraints(Aeq_x, beq_x, Aeq_u, beq_u)
```

Notes:
- Shapes across horizon:
  - x_min/x_max: nx × N, u_min/u_max: nu × (N−1). One-dimensional NumPy vectors are expanded automatically. Pass `None` for an unspecified bound.
- Linear vectors `blin_x`, `blin_u` can be 1×K or K×1; they are normalized internally.
- SOC `cu`, `cx` must be vectors (1×K or K×1 both accepted).

## API Reference

Core methods:
```python
solver.setup(A, B, Q, R, N, rho=1.0, fdyn=None, verbose=False, **settings)
solver.set_x0(x0)
solver.set_x_ref(x_ref)
solver.set_u_ref(u_ref)
solver.set_bound_constraints(x_min, x_max, u_min, u_max)
solver.set_linear_constraints(Alin_x, blin_x, Alin_u, blin_u)
solver.set_cone_constraints(Acu, qcu, cu, Acx, qcx, cx)
solver.set_equality_constraints(Aeq_x, beq_x, Aeq_u=None, beq_u=None)
solver.update_settings(abs_pri_tol=1e-3, abs_dua_tol=1e-3, max_iter=100, ...)
solution = solver.solve()
solver.codegen(output_dir)
solver.codegen_with_sensitivity(output_dir, dK, dP, dC1, dC2)
```

## Docs

See the website: `https://tinympc.org`.
