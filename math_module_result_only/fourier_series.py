"""Reusable Fourier-series helpers."""

import sympy as sp


def integrate_pieces(pieces, kernel, variable):
    """Integrate a kernel times a piecewise function.

    ``pieces`` is an iterable of ``(expression, lower_bound, upper_bound)``
    tuples. The pieces are integrated separately and then added.
    """
    return sp.Add(*[
        sp.integrate(expression * kernel, (variable, lower, upper))
        for expression, lower, upper in pieces
    ])


def fourier_coefficients(pieces, variable, half_period, harmonic):
    """Return ``a0, an, bn`` for a 2L-periodic function described by pieces."""
    theta = harmonic * sp.pi * variable / half_period
    a0 = sp.simplify(integrate_pieces(pieces, 1, variable) / half_period)
    an = sp.simplify(integrate_pieces(pieces, sp.cos(theta), variable) / half_period)
    bn = sp.simplify(integrate_pieces(pieces, sp.sin(theta), variable) / half_period)
    return a0, an, bn
