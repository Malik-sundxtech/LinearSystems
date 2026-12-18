"""Fourier transform helper (angular-frequency convention) with steps shown.

The integral is computed exactly once, as in ``math_module_result_only``.
The detailed steps (integration rules, antiderivative, bounds) are built
under a time limit and skipped if they take too long.
"""

import sympy as sp

from . import _display as d
from . import _steps


def fourier_angular_mellemregninger(
    expression, variable, frequency, lower=-sp.oo, upper=sp.oo, *,
    conds="piecewise", show=True,
):
    r"""Return the transform integral with F(w)=integral f(t)*exp(-i*w*t) dt.

    ``conds`` is passed to SymPy's integrator. Use ``conds="none"`` when the
    convergence is already known, for example for a Fourier transform at real
    frequency, to avoid unnecessary conditional branches in the result.
    """
    expression = sp.sympify(expression)
    integrand = expression * sp.exp(-sp.I * frequency * variable)
    raw = sp.integrate(integrand, (variable, lower, upper), conds=conds)
    result = sp.simplify(raw)
    if show:
        lhs = r"F(" + sp.latex(frequency) + ")"
        d.title("Fourier transform")
        d.chain("f(" + sp.latex(variable) + ")", expression)
        d.chain(lhs, sp.Integral(integrand, (variable, lower, upper)))
        d.show_steps(_steps.full_integral_steps, integrand, variable, lower, upper, result,
                     heading="Step by step")
        if raw != result:
            d.chain(lhs, raw)
        d.result(lhs, result)
    return result
