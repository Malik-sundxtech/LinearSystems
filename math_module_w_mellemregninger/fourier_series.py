"""Fourier-series helpers that display the integral for every piece.

Every integral is computed exactly once, the same way as in
``math_module_result_only``; the displayed integral forms are unevaluated
``sp.Integral`` objects, so showing them costs nothing.
"""

import sympy as sp

from . import _display as d
from . import _steps


def _piece_integrals(pieces, kernel, variable):
    """Return ``[(unevaluated Integral, value), ...]`` for every piece."""
    rows = []
    for expression, lower, upper in pieces:
        integrand = sp.sympify(expression) * kernel
        rows.append((
            sp.Integral(integrand, (variable, lower, upper)),
            sp.integrate(integrand, (variable, lower, upper)),
        ))
    return rows


def _show_pieces(rows):
    """Show each piece integral with its steps and value, then the sum."""
    for integral, value in rows:
        d.chain(integral, value)
        integrand, (variable, lower, upper) = integral.function, integral.limits[0]
        d.show_steps(_steps.full_integral_steps, integrand, variable, lower, upper, value)
    if len(rows) > 1:
        d.chain(r"\text{sum}", " + ".join(
            r"\left(" + sp.latex(value) + r"\right)" for _, value in rows
        ))


def integrate_pieces_mellemregninger(pieces, kernel, variable, *, show=True):
    """Integrate a kernel times a piecewise function.

    ``pieces`` is an iterable of ``(expression, lower_bound, upper_bound)``
    tuples. The pieces are integrated separately and then added.
    """
    rows = _piece_integrals(pieces, kernel, variable)
    total = sp.Add(*[value for _, value in rows])
    if show:
        d.title("Integral over the pieces")
        _show_pieces(rows)
        d.result(r"\int", total)
    return total


def fourier_coefficients_mellemregninger(pieces, variable, half_period, harmonic, *, show=True):
    """Return ``a0, an, bn`` for a 2L-periodic function described by pieces."""
    L = half_period
    theta = harmonic * sp.pi * variable / L
    results = []
    for label, kernel in (("a_0", sp.S.One), (f"a_{{{sp.latex(harmonic)}}}", sp.cos(theta)),
                          (f"b_{{{sp.latex(harmonic)}}}", sp.sin(theta))):
        rows = _piece_integrals(pieces, kernel, variable)
        total = sp.Add(*[value for _, value in rows])
        coefficient = sp.simplify(total / L)
        results.append(coefficient)
        if show:
            d.title(f"Coefficient ${label}$")
            d.math(label + r" = \frac{1}{L} \int_{-L}^{L} f(" + sp.latex(variable) + r")"
                   + (r"\," + sp.latex(kernel) if kernel != 1 else "")
                   + r"\, d" + sp.latex(variable) + r",\qquad L = " + sp.latex(L))
            if harmonic.is_integer and kernel != 1:
                d.note(r"Since $n$ is an integer: $\sin(n\pi)=0$ and $\cos(n\pi)=(-1)^n$.")
            _show_pieces(rows)
            d.chain(label, r"\frac{1}{" + sp.latex(L) + r"}\left(" + sp.latex(total) + r"\right)")
            d.result(label, coefficient)
    if show:
        v = sp.latex(variable)
        d.note("Series: $f(" + v + r") \sim \frac{a_0}{2} + \sum_{n=1}^{\infty}"
               r"\left(a_n \cos\frac{n\pi " + v + r"}{L} + b_n \sin\frac{n\pi " + v
               + r"}{L}\right)$")
    a0, an, bn = results
    return a0, an, bn
