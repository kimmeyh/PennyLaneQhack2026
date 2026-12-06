# Hobbyist practice work on a PennyLane QHack 2026 challenge. Not an official
# entry, never judged, and may contain errors. See README.md for the notice.
# Challenge text and starter code belong to the QHack organizers. My code: MIT.

"""Makes the QSVT angles and the constant C used in diffuse_and_conquer.py.

The solution divides A by a bit more than its largest eigenvalue, so every
eigenvalue lands between about 0.104 and 0.99. This script finds an odd
polynomial P(x) of degree 41 that is close to C/x from x = 0.1 to x = 1,
and that stays below 1 in size on all of [-1, 1] (QSVT needs this).
Then it turns P(x) into QSVT phase angles.

Run with:  uv run python challenges/diffuse_and_conquer_angles.py
It takes about 20 seconds.
"""
import json

import numpy as np
import pennylane as qp
from numpy.polynomial import chebyshev as cheb_tools

A_MIN = 0.1   # Smallest x where P(x) must match C/x.
DEGREE = 41   # Higher degree means a closer match, but more gates.

# Sample points on [A_MIN, 1], packed closer together near the two ends.
x = (np.cos(np.linspace(0, np.pi, 8000)) + 1) / 2 * (1 - A_MIN) + A_MIN

# Fit 1/x using only odd Chebyshev polynomials (T1, T3, T5, ...).
odd = list(range(1, DEGREE + 1, 2))
basis = np.stack([cheb_tools.chebval(x, [0] * j + [1]) for j in odd], axis=1)
fit, *_ = np.linalg.lstsq(basis, 1 / x, rcond=None)
cheb = np.zeros(DEGREE + 1)
cheb[odd] = fit

# Shrink P so its largest size on [-1, 1] is 0.99. The shrink factor is C.
largest = np.abs(cheb_tools.chebval(np.linspace(-1, 1, 200001), cheb)).max()
C = 0.99 / largest
cheb = cheb * C

# poly_to_angles wants plain power-series coefficients, lowest power first.
# The "root-finding" solver fails at this degree, so use "iterative".
angles = qp.poly_to_angles(cheb_tools.cheb2poly(cheb), "QSVT", angle_solver="iterative")

print("C =", repr(C))
print("phi_qsvt =", json.dumps([float(a) for a in angles]))
