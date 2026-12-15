"""Simulate the constrained cartpole with a freshly generated extension."""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def main():
    from cartpole_example_code_generation import A, B, generate, u_min, u_max

    output = Path("out/cartpole").resolve()
    generate(output)
    sys.path.insert(0, str(output))
    import tinympcgen

    x = np.array([0.5, 0.0, 0.0, 0.0])
    target = np.array([1.0, 0.0, 0.0, 0.0])
    tinympcgen.set_x_ref(target)
    xs = np.zeros((1000, 4))
    us = np.zeros((1000, 1))
    for i in range(len(xs)):
        tinympcgen.set_x0(x)
        result = tinympcgen.solve()
        if not tinympcgen.is_solved():
            raise RuntimeError(f"Generated solve did not converge at step {i}")
        us[i] = result["controls"]
        x = A @ x + B @ us[i]
        xs[i] = x

    if not np.all((us >= u_min) & (us <= u_max)):
        raise RuntimeError("Control outside the configured bounds")
    if not np.allclose(xs[-1], target, atol=1e-2):
        raise RuntimeError("Cartpole did not reach the reference")

    fig, axs = plt.subplots(2, 1, sharex=True)
    axs[0].plot(xs, label=["x (meters)", "theta (radians)", "x_dot (m/s)", "theta_dot (rad/s)"])
    axs[1].plot(us, label="control (Newtons)")
    axs[0].set_title("Cartpole trajectory over time")
    axs[1].set_xlabel("time steps (100Hz)")
    axs[0].legend(loc="upper right")
    axs[1].legend(loc="upper right")
    plt.show()


if __name__ == "__main__":
    main()
