import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import tinympc


class GeneratedSolverTest(unittest.TestCase):
    def test_solve_preserves_previous_results(self):
        solver = tinympc.TinyMPC()
        solver.setup(np.eye(2), np.eye(2), np.eye(2), np.eye(2), 6)
        x0 = np.array([0.4, -0.3])
        solver.set_x0(x0)
        first = solver.solve()
        self.assertTrue(solver.is_solved())
        saved = {key: values.copy() for key, values in first.items()}

        solver.set_x0(-x0)
        second = solver.solve()
        self.assertTrue(solver.is_solved())
        for key in ("states_all", "controls_all", "controls"):
            with self.subTest(key=key):
                self.assertFalse(np.array_equal(second[key], saved[key]))
                np.testing.assert_array_equal(first[key], saved[key])
                self.assertTrue(first[key].flags.writeable)
                self.assertFalse(np.shares_memory(first[key], second[key]))

        np.testing.assert_array_equal(first["controls"], first["controls_all"][0])
        self.assertFalse(np.shares_memory(first["controls"], first["controls_all"]))

    def test_iteration_limit(self):
        solver = tinympc.TinyMPC()
        self.assertFalse(solver.is_solved())
        solver.setup(
            np.array([[1.0, 0.1], [0.0, 1.0]]), np.array([[0.005], [0.1]]),
            np.diag([10.0, 1.0]), np.array([[0.2]]), 16, max_iter=1,
            abs_pri_tol=1e-6, abs_dua_tol=1e-6,
        )
        solver.set_x0(np.array([0.2, -0.05]))
        self.assertFalse(solver.is_solved())
        self.assertNotEqual(solver._solver.solve(), 0)
        self.assertFalse(solver.is_solved())
        solver.update_settings(max_iter=500)
        solver.solve()
        self.assertTrue(solver.is_solved())

    def test_trajectories(self):
        self.check_trajectory(False, False)

    def test_adaptive_trajectories(self):
        for recache in (False, True):
            with self.subTest(recache=recache):
                self.check_trajectory(True, recache)

    def check_trajectory(self, adaptive, recache):
        solver = tinympc.TinyMPC()
        solver.setup(
            np.array([[1.0, 0.1], [0.0, 1.0]]), np.array([[0.005], [0.1]]),
            np.diag([10.0, 1.0]), np.array([[0.2]]), 16,
            x_min=np.full(2, -np.inf), x_max=np.full(2, np.inf),
            u_min=np.array([-0.75]), u_max=np.array([0.75]),
            abs_pri_tol=1e-6, abs_dua_tol=1e-6, max_iter=500,
        )
        self.assertFalse(solver.settings.adaptive_rho)
        if adaptive:
            solver.update_settings(adaptive_rho=True, adaptive_rho_recache=recache)
        with tempfile.TemporaryDirectory() as root:
            output = Path(root) / "generated project"
            solver.codegen(output)
            data = (output / "src" / "tiny_data.cpp").read_text()
            self.assertIn(f"settings.adaptive_rho = {int(adaptive)};", data)
            self.assertIn(f"settings.adaptive_rho_recache = {int(recache)};", data)
            solver.set_x0(np.array([0.2, -0.05]))
            solver.set_x_ref(np.array([0.4, 0.0]))
            solver.set_u_ref(np.array([0.0]))
            host = solver.solve()
            self.assertTrue(solver.is_solved())
            self.assertAlmostEqual(host["controls"][0], 0.75, places=5)

            # Use a fresh interpreter so another test's tinympcgen cannot be reused.
            subprocess.run([sys.executable, "-c", """
import numpy as np
import tinympcgen as generated
generated.set_x0(np.array([0.2, -0.05]))
generated.set_x_ref(np.array([0.4, 0.0]))
generated.set_u_ref(np.array([0.0]))
assert not generated.is_solved()
first = generated.solve()
assert generated.is_solved()
generated.set_x0(np.array([0.6, 0.05]))
second = generated.solve()
assert generated.is_solved() and second["controls"][0] < 0
assert not np.shares_memory(first["controls"], first["controls_all"])
for key in first:
    assert first[key].flags.writeable
    assert not np.shares_memory(first[key], second[key])
# Compare the original result with the host only after reusing the solver.
np.savez("solution.npz", **first)
"""], cwd=output, check=True)
            with np.load(output / "solution.npz") as generated:
                for key in ("states_all", "controls_all", "controls"):
                    self.assertEqual(generated[key].shape, host[key].shape)
                    np.testing.assert_allclose(generated[key], host[key], atol=1e-8, rtol=0)


if __name__ == "__main__":
    unittest.main()
