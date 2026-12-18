"""Helpers for modulus and principal argument of complex expressions."""

import sympy as sp


def modulus(expression):
    """Return a readable modulus, preserving real expressions inside bars."""
    value = sp.sympify(expression)
    if value.is_nonnegative is True:
        return value
    if value.is_real is True:
        return sp.Abs(value)
    return sp.simplify(sp.Abs(value))


def _exponential_phase(value):
    """Extract the phase from a positive amplitude times one complex exponential."""
    exponential_form = sp.simplify(value.rewrite(sp.exp))
    exponential_factors = exponential_form.atoms(sp.exp)
    if len(exponential_factors) != 1:
        return None

    exponential = next(iter(exponential_factors))
    exponent = exponential.args[0]
    amplitude = sp.simplify(
        (exponential_form / exponential) * sp.exp(sp.re(exponent))
    )
    if amplitude.is_positive is True:
        return sp.simplify(sp.im(exponent))
    return None


def argument(expression, *, return_in_arg=True):
    """Return an argument in radians.

    By default, return SymPy's principal argument. For a real-valued
    expression, return 0 when it is positive, pi when it is negative, and nan
    when it is zero. With ``return_in_arg=False``, return a simple unwrapped
    phase for expressions SymPy can rewrite as a positive amplitude times one
    complex exponential. That phase is a representative modulo ``2*pi``.
    """
    value = sp.sympify(expression)
    if value.is_zero is True:
        return sp.nan
    if value.is_real is True:
        return sp.Piecewise(
            (sp.S.Zero, value > 0),
            (sp.pi, value < 0),
            (sp.nan, True),
        )
    if not return_in_arg:
        phase = _exponential_phase(value)
        if phase is not None:
            return phase
    return sp.simplify(sp.arg(value))
