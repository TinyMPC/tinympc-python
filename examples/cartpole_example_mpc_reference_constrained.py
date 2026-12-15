import tinympc
import numpy as np
import matplotlib.pyplot as plt

A = np.array([[1.0, 0.01, 0.0, 0.0],
              [0.0, 1.0, 0.039, 0.0],
              [0.0, 0.0, 1.002, 0.01],
              [0.0, 0.0, 0.458, 1.002]])
B = np.array([[0.0  ],
              [0.02 ],
              [0.0  ],
              [0.067]])
Q = np.diag([10.0, 1, 10, 1])
R = np.diag([1.0])

# At 100 Hz, look ahead half a second to account for the force limit.
N = 50

prob = tinympc.TinyMPC()

# Define input constraints
u_min = np.array([-0.45])
u_max = np.array([0.45])
prob.setup(A, B, Q, R, N, rho=1.0, u_min=u_min, u_max=u_max)

# Goal must be another equilibrium position
prob.set_x_ref(np.array([1.0, 0, 0, 0]))

# Set initial condition
x0 = np.array([0.5, 0, 0, 0])

Nsim = 980
xs = np.zeros((Nsim, 4))
us = np.zeros((Nsim, 1))
for i in range(Nsim):
    prob.set_x0(x0) # Set first state in horizon
    solution = prob.solve()
    if not prob.is_solved():
        raise RuntimeError(f"Cartpole solve did not converge at step {i}")
    x0 = A@x0 + B@solution["controls"] # Simulate forward
    xs[i] = x0
    us[i] = solution["controls"]

if not np.all((us >= u_min) & (us <= u_max)):
    raise RuntimeError("Control outside the configured bounds")
if not np.allclose(xs[-1], [1, 0, 0, 0], atol=1e-2):
    raise RuntimeError("Cartpole did not reach the reference")

fig, axs = plt.subplots(2, 1, sharex=True)
axs[0].plot(xs, label=["x (meters)", "theta (radians)", "x_dot (m/s)", "theta_dot (rad/s)"])
axs[1].plot(us, label="control (Newtons)")
axs[0].set_title("Cartpole trajectory over time")
axs[1].set_xlabel("time steps (100Hz)")
axs[0].legend(loc="upper right")
axs[1].legend(loc="upper right")
plt.show()
