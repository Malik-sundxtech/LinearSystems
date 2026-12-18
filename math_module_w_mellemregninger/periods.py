"""Fundamental periods of symbolic expressions, with steps shown."""

import sympy as sp
from sympy.calculus.util import periodicity

from . import _display as d


def fundamental_period_mellemregninger(expression, variable, *, show=True):
    """Return the fundamental period SymPy can determine, or ``None`` if aperiodic.

    With ``show=True`` the period of every added term is listed (cheap: it is
    the same ``periodicity`` call on smaller pieces); the total period is the
    least common multiple of those.
    """
    expression = sp.sympify(expression)
    raw = periodicity(expression, variable)
    result = None if raw is None else sp.simplify(raw)
    if show:
        d.title("Fundamental period")
        d.chain("f(" + sp.latex(variable) + ")", expression)
        terms = [term for term in sp.Add.make_args(expression) if term.has(variable)]
        if len(terms) > 1:
            for term in terms:
                period = periodicity(term, variable)
                d.math(r"T\left(" + sp.latex(term) + r"\right) = "
                       + (sp.latex(period) if period is not None else r"\text{aperiodic}"))
            d.note("The period of the sum is the least common multiple of these:")
        d.result("T", result if result is not None else r"\text{aperiodic}")
    return result
