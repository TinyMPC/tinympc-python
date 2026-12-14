import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import tinympc


class GeneratedSolverTest(unittest.TestCase):
    def test_trajectories(self):
        solver = tinympc.TinyMPC()
        solver.setup(
            np.array([[1.0, 0.1], [0.0, 1.0]]), np.array([[0.005], [0.1]]),
            np.diag([10.0, 1.0]), np.array([[0.2]]), 16,
            x_min=np.full(2, -np.inf), x_max=np.full(2, np.inf),
            u_min=np.array([-0.75]), u_max=np.array([0.75]),
            abs_pri_tol=1e-6, abs_dua_tol=1e-6, max_iter=500,
        )
        with tempfile.TemporaryDirectory() as root:
            output = Path(root) / "generated project"
            solver.codegen(output)
            solver.set_x0(np.array([0.2, -0.05]))
            solver.set_x_ref(np.array([0.4, 0.0]))
            solver.set_u_ref(np.array([0.0]))
            host = solver.solve()
            self.assertTrue(solver._solver.solution.solved)
            self.assertAlmostEqual(host["controls"][0], 0.75, places=5)

            # Use a fresh interpreter so another test's tinympcgen cannot be reused.
            subprocess.run([sys.executable, "-c", """
import numpy as np
import tinympcgen as generated
generated.set_x0(np.array([0.2, -0.05]))
generated.set_x_ref(np.array([0.4, 0.0]))
generated.set_u_ref(np.array([0.0]))
np.savez("solution.npz", **generated.solve())
"""], cwd=output, check=True)
            with np.load(output / "solution.npz") as generated:
                for key in ("states_all", "controls_all", "controls"):
                    np.testing.assert_allclose(generated[key], host[key], atol=1e-8, rtol=0)


if __name__ == "__main__":
    unittest.main()
