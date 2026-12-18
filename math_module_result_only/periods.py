"""Helpers for finding fundamental periods of symbolic expressions."""

import sympy as sp
from sympy.calculus.util import periodicity


def fundamental_period(expression, variable):
    """Return the fundamental period SymPy can determine, or ``None`` if aperiodic."""
    result = periodicity(sp.sympify(expression), variable)
    return None if result is None else sp.simplify(result)
