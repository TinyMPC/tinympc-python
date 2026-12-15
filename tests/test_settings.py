import tinympc
import numpy as np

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

N = 2

intf = tinympc.TinyMPC()

intf.setup(A, B, Q, R, N, abs_pri_tol=5)

# Reuse the interface and exercise both setup and live settings updates.
intf.setup(A, B, Q, R, N, rho=85, adaptive_rho=True, adaptive_rho_recache=True)
assert intf.settings.adaptive_rho and intf.settings.adaptive_rho_recache
assert intf.settings.adaptive_rho_min == intf.settings.adaptive_rho_max == 0
intf.update_settings(adaptive_rho_min=60., adaptive_rho_max=100., adaptive_rho_recache=False)
assert intf.settings.adaptive_rho_min == 60. and intf.settings.adaptive_rho_max == 100.
assert intf.settings.adaptive_rho and not intf.settings.adaptive_rho_recache
intf.update_settings(adaptive_rho=False, adaptive_rho_enable_clipping=False)
assert not intf.settings.adaptive_rho and not intf.settings.adaptive_rho_enable_clipping
