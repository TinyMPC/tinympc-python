"""
Rocket Landing with Constraints
Based on: https://github.com/TinyMPC/TinyMPC/blob/main/examples/rocket_landing_mpc.cpp
"""

import tinympc
import numpy as np
import matplotlib.pyplot as plt

# Problem dimensions
NSTATES = 6  # [x, y, z, vx, vy, vz] 
NINPUTS = 3  # [thrust_x, thrust_y, thrust_z]
NHORIZON = 10

# System dynamics (from rocket_landing_params_20hz.hpp)
A = np.array([
    [1.0, 0.0, 0.0, 0.05, 0.0, 0.0],
    [0.0, 1.0, 0.0, 0.0, 0.05, 0.0],
    [0.0, 0.0, 1.0, 0.0, 0.0, 0.05],
    [0.0, 0.0, 0.0, 1.0, 0.0, 0.0],
    [0.0, 0.0, 0.0, 0.0, 1.0, 0.0],
    [0.0, 0.0, 0.0, 0.0, 0.0, 1.0]
])

B = np.array([
    [0.000125, 0.0, 0.0],
    [0.0, 0.000125, 0.0],
    [0.0, 0.0, 0.000125],
    [0.005, 0.0, 0.0],
    [0.0, 0.005, 0.0],
    [0.0, 0.0, 0.005]
])

fdyn = np.array([0.0, 0.0, -0.0122625, 0.0, 0.0, -0.4905]).reshape(-1, 1)
Q = np.diag([101.0, 101.0, 101.0, 101.0, 101.0, 101.0])  # From parameter file
R = np.diag([2.0, 2.0, 2.0])  # From parameter file

# Box constraints
x_min = np.array([-5.0, -5.0, -0.5, -10.0, -10.0, -20.0])
x_max = np.array([5.0, 5.0, 100.0, 10.0, 10.0, 20.0])
u_min = np.array([-10.0, -10.0, -10.0])
u_max = np.array([105.0, 105.0, 105.0])

# SOC constraints 
cx = np.array([0.5])    # coefficients for state cones (mu)
cu = np.array([0.25])   # coefficients for input cones (mu)
Acx = np.array([0])     # start indices for state cones
Acu = np.array([0])     # start indices for input cones  
qcx = np.array([3])     # dimensions for state cones
qcu = np.array([3])     # dimensions for input cones

# Setup solver
cone_constraints = {
    'Acu': Acu, 'qcu': qcu, 'cu': cu,
    'Acx': Acx, 'qcx': qcx, 'cx': cx
}

solver = tinympc.TinyMPC()
solver.setup(A, B, Q, R, NHORIZON, rho=1.0, fdyn=fdyn,
             max_iter=100, abs_pri_tol=1e-5, abs_dua_tol=1e-5,
             x_min=x_min, x_max=x_max, u_min=u_min, u_max=u_max,
             cone_constraints=cone_constraints)

# A quadratic descent reaches the ground with zero speed. Pad the endpoint
# so the final prediction horizon can look past the end of the simulation.
steps = 200
dt = A[0, 3]
remaining = np.maximum(1 - np.arange(steps + NHORIZON) / steps, 0)
start = np.array([4.0, 2.0, 22.0])[:, None]
position = start * remaining**2
velocity = -2 * start * remaining / (steps * dt)
x_ref = np.vstack((position, velocity))
# Use the model's affine term and input gain for the matching input reference.
u_ref = (np.diff(velocity, axis=1) - fdyn[3:]) / B[3, 0]

xinit = x_ref[:, 0].copy()
xinit[:2] += [0.4, 0.2]  # Start off the reference to exercise feedback.
xgoal = np.zeros(NSTATES)
x_current = xinit.copy()
trajectory = np.empty((steps, NSTATES))
controls = np.empty((steps, NINPUTS))
tol = 1e-5

for k in range(steps):
    solver.set_x0(x_current)
    solver.set_x_ref(x_ref[:, k:k + NHORIZON])
    solver.set_u_ref(u_ref[:, k:k + NHORIZON - 1])
    result = solver.solve()
    if not solver.is_solved():
        raise RuntimeError(f"Solver did not converge at step {k}")

    u = result["controls"]
    x_current = A @ x_current + B @ u + fdyn.ravel()
    trajectory[k] = x_current
    controls[k] = u

    # Check the simulated state and applied control, including both cones.
    feasible = (
        np.all((u >= u_min - tol) & (u <= u_max + tol))
        and np.all((x_current >= x_min - tol) & (x_current <= x_max + tol))
        and np.linalg.norm(u[:2]) <= cu[0] * u[2] + tol
        and np.linalg.norm(x_current[:2]) <= cx[0] * x_current[2] + tol
        and x_current[2] >= -tol
    )
    if not feasible:
        raise RuntimeError(f"Constraint violation at step {k}")

distance = np.linalg.norm(x_current[:3])
speed = np.linalg.norm(x_current[3:])
print(f"Final distance {distance:.6f} m, speed {speed:.6f} m/s")
if distance > 1e-3 or speed > 1e-3:
    raise RuntimeError("Simulation ended before reaching the goal")

# Plotting
fig, axes = plt.subplots(2, 2, figsize=(12, 10))
fig.suptitle('Rocket Landing with Constraints', fontsize=16)

# 2D trajectory (X-Y view)
ax1 = axes[0, 0]
ax1.plot(trajectory[:, 0], trajectory[:, 1], 'b-', linewidth=2, label='Trajectory')
ax1.scatter(xinit[0], xinit[1], c='red', s=100, label='Start')
ax1.scatter(xgoal[0], xgoal[1], c='green', s=100, label='Goal')
ax1.set_xlabel('X (m)')
ax1.set_ylabel('Y (m)')
ax1.legend()
ax1.set_title('2D Trajectory (X-Y)')
ax1.grid(True)

# Position vs time
ax2 = axes[0, 1]
time_steps = np.arange(len(trajectory))
ax2.plot(time_steps, trajectory[:, 0], 'r-', label='X')
ax2.plot(time_steps, trajectory[:, 1], 'g-', label='Y')
ax2.plot(time_steps, trajectory[:, 2], 'b-', label='Z')
ax2.axhline(y=0, color='k', linestyle='--', alpha=0.5, label='Ground')
ax2.set_xlabel('Time Step')
ax2.set_ylabel('Position (m)')
ax2.legend()
ax2.set_title('Position vs Time')
ax2.grid(True)

# Velocity vs time
ax3 = axes[1, 0]
ax3.plot(time_steps, trajectory[:, 3], 'r-', label='Vx')
ax3.plot(time_steps, trajectory[:, 4], 'g-', label='Vy')
ax3.plot(time_steps, trajectory[:, 5], 'b-', label='Vz')
ax3.set_xlabel('Time Step')
ax3.set_ylabel('Velocity (m/s)')
ax3.legend()
ax3.set_title('Velocity vs Time')
ax3.grid(True)

# Thrust vs time
ax4 = axes[1, 1]
ax4.plot(time_steps, controls[:, 0], 'r-', label='Thrust X')
ax4.plot(time_steps, controls[:, 1], 'g-', label='Thrust Y')
ax4.plot(time_steps, controls[:, 2], 'b-', label='Thrust Z')
ax4.set_xlabel('Time Step')
ax4.set_ylabel('Thrust (N)')
ax4.legend()
ax4.set_title('Thrust vs Time')
ax4.grid(True)

plt.tight_layout()
plt.show()
