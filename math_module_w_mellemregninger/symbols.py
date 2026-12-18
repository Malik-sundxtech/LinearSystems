"""Shared symbols (identical to math_module_result_only.symbols)."""

import sympy as sp

# Independent variables and common parameters
t, x, y, z = sp.symbols("t x y z", real=True)
s = sp.symbols("s")  # Complex Laplace variable (no real-only assumption)
omega = sp.symbols("omega", real=True)
T, a = sp.symbols("T a", positive=True, real=True)
n = sp.symbols("n", integer=True, positive=True)
