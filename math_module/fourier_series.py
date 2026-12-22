"""Fourier series, shown step by step in a notebook.

Usage in a notebook::

    from math_module import fourier_series
    fourier_series(8, 2)

``fourier_series`` handles the square wave ``f(t) = -amplitude`` on
``(-L, 0)`` and ``amplitude`` on ``(0, L)``. For any other piecewise function
use ``fourier_coefficients(pieces, t, L, n)``.
"""

import sympy as sp

from . import _display as d
from . import _steps
from .symbols import n, t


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


def _show_pieces_function(pieces, variable):
    """Show f as cases, one line per piece."""
    v = sp.latex(variable)
    lines = [sp.latex(sp.sympify(expression)) + " & " + sp.latex(lower) + " < " + v + " < "
             + sp.latex(upper) for expression, lower, upper in pieces]
    d.math("f(" + v + r") = \begin{cases} " + r" \\ ".join(lines) + r" \end{cases}")


def integrate_pieces(pieces, kernel, variable, *, show=True):
    """Integrate a kernel times a piecewise function.

    ``pieces`` is an iterable of ``(expression, lower_bound, upper_bound)``
    tuples. The pieces are integrated separately and then added.
    """
    pieces = list(pieces)
    rows = _piece_integrals(pieces, kernel, variable)
    total = sp.Add(*[value for _, value in rows])
    if show:
        d.section("Function")
        _show_pieces_function(pieces, variable)
        d.math(r"\text{kernel} = " + sp.latex(kernel))
        d.section("Integral over each piece")
        _show_pieces(rows)
        d.section("Result")
        d.result(r"\int", total)
    return total


def _coefficients(pieces, variable, L, harmonic, show):
    """Compute (and optionally show the working for) ``a0, an, bn``."""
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
    return tuple(results)


def _show_series(variable, harmonic, L, a0, an, bn, terms):
    """Show the coefficients, the series and its first non-zero terms."""
    theta = harmonic * sp.pi * variable / L
    term = an * sp.cos(theta) + bn * sp.sin(theta)
    series = sp.Sum(term, (harmonic, 1, sp.oo))
    constant = sp.simplify(a0 / 2)

    d.math(r"a_0 = " + sp.latex(a0) + r",\qquad a_n = " + sp.latex(an)
           + r",\qquad b_n = " + sp.latex(bn))
    lhs = r"f(" + sp.latex(variable) + r") \sim "
    d.math(r"\boxed{" + lhs + (sp.latex(constant) + " + " if constant != 0 else "")
           + sp.latex(series) + "}")

    written = []
    k = 1
    while len(written) < terms and k < 20 * terms:
        value = sp.simplify(term.subs(harmonic, k))
        if value != 0:
            written.append(value)
        k += 1
    if written:
        parts = ([constant] if constant != 0 else []) + written
        d.note(f"First {len(written)} non-zero terms:")
        d.math(lhs + " + ".join(sp.latex(p) for p in parts) + r" + \cdots")
    return series


def fourier_coefficients(pieces, variable, half_period, harmonic, *, terms=4, show=True):
    """Return ``a0, an, bn`` for a 2L-periodic function described by pieces.

    ``pieces`` is a list of ``(expression, lower_bound, upper_bound)`` tuples
    covering ``[-L, L]``. With ``show=True`` the function, the working for each
    coefficient and the resulting series are displayed.
    """
    pieces = list(pieces)
    L = sp.sympify(half_period)
    if show:
        d.section("Original function")
        _show_pieces_function(pieces, variable)
        d.math(r"L = " + sp.latex(L) + r",\qquad \text{period } 2L = " + sp.latex(2 * L))
        d.section("Fourier coefficients")
    a0, an, bn = _coefficients(pieces, variable, L, harmonic, show)
    if show:
        d.section("Fourier series")
        _show_series(variable, harmonic, L, a0, an, bn, terms)
    return a0, an, bn


def fourier_series(amplitude, L, *, variable=t, harmonic=n, terms=4, steps=True, show=True):
    """Find and display the Fourier series of a square wave.

    ``amplitude`` is the height of the wave and ``L`` the half period.
    ``terms`` is how many non-zero terms of the series are written out, and
    ``steps=False`` hides the coefficient calculations. Returns the series as
    an unevaluated ``sp.Sum``, together with ``(a0, an, bn)``.
    """
    A, L = sp.sympify(amplitude), sp.sympify(L)
    v = variable
    pieces = [(-A, -L, 0), (A, 0, L)]

    if show:
        d.section("Original function")
        _show_pieces_function(pieces, v)
        d.math(r"L = " + sp.latex(L) + r",\qquad \text{period } 2L = " + sp.latex(2 * L)
               + r",\qquad f(" + sp.latex(v) + r" + " + sp.latex(2 * L) + r") = f("
               + sp.latex(v) + r")")
        if steps:
            d.section("Fourier coefficients")
    a0, an, bn = _coefficients(pieces, v, L, harmonic, show and steps)

    theta = harmonic * sp.pi * v / L
    series = sp.Sum(an * sp.cos(theta) + bn * sp.sin(theta), (harmonic, 1, sp.oo))
    if show:
        d.section("Fourier series")
        _show_series(v, harmonic, L, a0, an, bn, terms)
    return series, (a0, an, bn)
