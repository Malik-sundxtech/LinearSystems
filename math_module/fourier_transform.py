"""Fourier transform (angular-frequency convention), shown step by step.

``fourier_angular`` handles

* ordinary functions: one integral with the integration steps,
* piecewise functions and ``|t|``: the integral is split into one integral
  per piece (zero pieces are skipped) and the pieces are added,
* Dirac deltas: the sifting property is used for every term.

``fourier_time_shift`` shows that shifting a function multiplies its
transform by ``exp(-i*omega*a)``.
"""

import sympy as sp

from . import _display as d
from . import _steps


def _pieces(expression, variable, lower, upper):
    """Split a piecewise expression into ``[(expr, a, b), ...]`` over ``[lower, upper]``.

    Returns None when the expression has no ``Piecewise`` or ``Abs`` of the variable.
    """
    if not expression.has(sp.Piecewise) and not any(
            arg.has(variable) for arg in expression.atoms(sp.Abs)):
        return None
    folded = sp.piecewise_fold(expression.rewrite(sp.Piecewise))
    if not isinstance(folded, sp.Piecewise):
        return None
    pieces = []
    for piece, interval in folded.as_expr_set_pairs(sp.Interval(lower, upper)):
        if piece == 0:
            continue
        parts = interval.args if isinstance(interval, sp.Union) else (interval,)
        for part in parts:
            if isinstance(part, sp.Interval) and part.measure != 0:
                pieces.append((piece, part.start, part.end))
    return sorted(pieces, key=lambda p: (p[1] != -sp.oo, p[1]))


def _integrate(integrand, variable, lower, upper, conds):
    return sp.integrate(integrand, (variable, lower, upper), conds=conds)


def _show_function(expression, variable, pieces, name="f"):
    v = sp.latex(variable)
    d.chain(name + "(" + v + ")", expression)
    if pieces:
        lines = [sp.latex(p) + r" & " + sp.latex(a) + " < " + v + " < " + sp.latex(b)
                 for p, a, b in pieces]
        d.math(name + "(" + v + r") = \begin{cases} " + r" \\ ".join(lines)
               + r" \\ 0 & \text{otherwise} \end{cases}")


def _transform(expression, variable, frequency, lower, upper, conds, show, name="F"):
    """Compute the transform and show the working; return the simplified result."""
    kernel = sp.exp(-sp.I * frequency * variable)
    lhs = name + "(" + sp.latex(frequency) + ")"
    pieces = _pieces(expression, variable, lower, upper)

    if expression.has(sp.DiracDelta) and pieces is None:
        terms = sp.Add.make_args(sp.expand(expression))
        values = [_integrate(term * kernel, variable, lower, upper, conds) for term in terms]
        result = sp.simplify(sp.Add(*values))
        if show:
            d.note("Use the sifting property of the delta function on every term:")
            d.math(r"\int_{-\infty}^{\infty}\delta(" + sp.latex(variable) + r" - t_0)\,"
                   + sp.latex(kernel) + r"\, d" + sp.latex(variable)
                   + r" = e^{-i" + sp.latex(frequency) + r" t_0}")
            for term, value in zip(terms, values):
                d.chain(sp.Integral(term * kernel, (variable, lower, upper)), value)
            d.chain(lhs, " + ".join(r"\left(" + sp.latex(v) + r"\right)" for v in values))
            rewritten = sp.simplify(result.rewrite(sp.sin))
            if rewritten != result:
                d.chain(lhs, result, rewritten)
                result = rewritten
        return result

    if pieces is not None:
        values = []
        if show:
            d.note("Split the integral into one integral per piece (the function is 0 elsewhere):")
            d.chain(lhs, " + ".join(
                sp.latex(sp.Integral(p * kernel, (variable, a, b))) for p, a, b in pieces))
        for piece, a, b in pieces:
            integrand = piece * kernel
            value = sp.simplify(_integrate(integrand, variable, a, b, conds))
            values.append(value)
            if show:
                d.title("Piece $" + sp.latex(a) + " < " + sp.latex(variable) + " < "
                        + sp.latex(b) + "$")
                d.chain(sp.Integral(integrand, (variable, a, b)), value)
                d.show_steps(_steps.full_integral_steps, integrand, variable, a, b, value)
        result = sp.simplify(sp.Add(*values))
        if show and len(values) > 1:
            d.title("Add the pieces")
            d.chain(lhs, " + ".join(r"\left(" + sp.latex(v) + r"\right)" for v in values), result)
        return result

    integrand = expression * kernel
    raw = _integrate(integrand, variable, lower, upper, conds)
    result = sp.simplify(raw)
    if show:
        d.chain(lhs, sp.Integral(integrand, (variable, lower, upper)))
        d.show_steps(_steps.full_integral_steps, integrand, variable, lower, upper, result)
        if raw != result:
            d.chain(lhs, raw)
    return result


def _show_value_at(result, frequency, point, name="F"):
    """Show F(point), using a limit when F has a removable singularity there."""
    direct = result.subs(frequency, point)
    value = sp.simplify(sp.limit(result, frequency, point))
    lhs = name + "(" + sp.latex(point) + ")"
    if direct.has(sp.nan, sp.zoo) or not direct.is_finite:
        d.note(f"${sp.latex(frequency)} = {sp.latex(point)}$ gives $0/0$ (removable singularity), so use the limit:")
        d.chain(lhs, r"\lim_{" + sp.latex(frequency) + r"\to " + sp.latex(point) + "}"
                + name + "(" + sp.latex(frequency) + ")", value)
    d.result(lhs, value)
    return value


def fourier_angular(expression, variable, frequency, lower=-sp.oo, upper=sp.oo, *,
                    conds="none", evaluate_at=None, show=True):
    r"""Return the transform F(w) = integral f(t)*exp(-i*w*t) dt.

    ``expression`` may be an ordinary function, a ``sp.Piecewise`` (or contain
    ``sp.Abs(t)``), or a sum of ``sp.DiracDelta`` terms. ``lower``/``upper``
    restrict the integral. ``evaluate_at`` also shows F at that frequency
    (with a limit at a removable singularity such as w = 0). ``conds`` is
    passed to SymPy's integrator.
    """
    expression = sp.sympify(expression)
    if show:
        d.section("Original function")
        _show_function(expression, variable, _pieces(expression, variable, lower, upper))
        d.section("Step by step")
    result = _transform(expression, variable, frequency, lower, upper, conds, show)
    if show:
        d.section("Fourier transform")
        d.result("F(" + sp.latex(frequency) + ")", result)
    if show and evaluate_at is not None:
        d.section(f"Value at ${sp.latex(frequency)} = {sp.latex(evaluate_at)}$")
        _show_value_at(result, frequency, evaluate_at)
    return result


def fourier_time_shift(expression, shift, variable, frequency, *, show=True):
    """Show that f1(t) = f0(t - shift) has transform F1 = exp(-i*w*shift) * F0.

    Returns ``(F0, F1)``. Both transforms are computed, the substitution
    ``x = t - shift`` is shown, and the identity is checked with SymPy.
    """
    f0 = sp.sympify(expression)
    f1 = f0.subs(variable, variable - shift)
    a, v, w = sp.latex(shift), sp.latex(variable), sp.latex(frequency)
    if show:
        d.section("Functions")
        _show_function(f0, variable, _pieces(f0, variable, -sp.oo, sp.oo), "f_0")
        _show_function(f1, variable, _pieces(f1, variable, -sp.oo, sp.oo), "f_1")
        d.math("f_1(" + v + ") = f_0(" + v + " - " + a + ")")
        d.section("Fourier transform of $f_0$")
    F0 = _transform(f0, variable, frequency, -sp.oo, sp.oo, "none", show, "F_0")
    if show:
        d.result("F_0(" + w + ")", F0)
        d.section("Fourier transform of $f_1$")
    F1 = _transform(f1, variable, frequency, -sp.oo, sp.oo, "none", show, "F_1")
    if show:
        d.result("F_1(" + w + ")", F1)
        d.section("Proof by substitution")
        d.math("F_1(" + w + r") = \int_{-\infty}^{\infty} f_0(" + v + " - " + a + r")\,e^{-i" + w + v
               + r"}\, d" + v)
        d.math(r"x = " + v + " - " + a + r":\quad F_1(" + w + r") = \int_{-\infty}^{\infty} f_0(x)\,e^{-i"
               + w + r"(x + " + a + r")}\, dx = e^{-i" + w + a + r"} \int_{-\infty}^{\infty} f_0(x)\,e^{-i"
               + w + r"x}\, dx = e^{-i" + w + a + r"}F_0(" + w + ")")
        difference = sp.simplify((F1 - sp.exp(-sp.I * frequency * shift) * F0).rewrite(sp.exp))
        d.title("Check with SymPy")
        d.chain("F_1(" + w + r") - e^{-i" + w + a + r"}F_0(" + w + ")", difference)
        d.section("Result")
        d.result("F_1(" + w + ")", r"e^{-i" + w + a + r"}F_0(" + w + ")")
    return F0, F1
