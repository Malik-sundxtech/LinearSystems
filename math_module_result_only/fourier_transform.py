"""Fourier transform helpers using the notebook's angular-frequency convention."""

import sympy as sp


def fourier_angular(
    expression, variable, frequency, lower=-sp.oo, upper=sp.oo, *, conds="piecewise"
):
    r"""Return the transform integral with F(w)=integral f(t)*exp(-i*w*t) dt.

    ``conds`` is passed to SymPy's integrator. Use ``conds="none"`` when the
    convergence is already known, for example for a Fourier transform at real
    frequency, to avoid unnecessary conditional branches in the result.
    """
    return sp.simplify(sp.integrate(
        expression * sp.exp(-sp.I * frequency * variable),
        (variable, lower, upper),
        conds=conds,
    ))
