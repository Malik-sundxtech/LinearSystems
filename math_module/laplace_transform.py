"""Laplace transform helpers wrapping SymPy's transform routines, with steps shown.

The answers come straight from SymPy. The detailed steps (table rules, partial fractions with the cover-up method,
completing the square, the time-shift theorem) are built under a time limit
and skipped if they take too long.
"""

import sympy as sp

from . import _display as d
from . import _steps
from .fourier_transform import _pieces, _show_function


def _general_branch(value):
    """Drop the separate s = 0 case SymPy adds to some definite integrals."""
    if isinstance(value, sp.Piecewise):
        return value.args[0][0]
    return value


def laplace_transform(expression, variable, transform_variable, *, noconds=True,
                      evaluate_at=None, show=True):
    """Compute the one-sided Laplace transform of an expression.

    * A ``sp.Piecewise`` function is integrated piece by piece over its
      non-zero intervals in ``[0, oo)``, with the integration steps shown.
    * Trigonometric functions of a shifted argument, such as ``cos(2t + 1)``,
      are expanded first so the table entries apply.
    * ``evaluate_at`` also shows F at that value of s. This is the trick for
      integrals such as ``integral_0^oo t^5 e^{-5t} dt = F(5)`` with ``f = t^5``.
    """
    expression = sp.sympify(expression)
    t, s = variable, transform_variable
    lhs = "F(" + sp.latex(s) + ")"
    pieces = _pieces(expression, t, 0, sp.oo)
    if show:
        d.section("Original function")
        _show_function(expression, t, pieces)
        d.section("Step by step")
        d.chain(lhs, r"\int_0^\infty f(" + sp.latex(t) + r")\,e^{-" + sp.latex(s)
                + sp.latex(t) + r"}\, d" + sp.latex(t))

    if pieces is not None:
        values = []
        for piece, a, b in pieces:
            integrand = piece * sp.exp(-s * t)
            value = sp.simplify(_general_branch(sp.integrate(integrand, (t, a, b), conds="none")))
            values.append(value)
            if show:
                d.title("Piece $" + sp.latex(a) + " < " + sp.latex(t) + " < " + sp.latex(b) + "$")
                d.chain(sp.Integral(integrand, (t, a, b)), value)
                d.show_steps(_steps.full_integral_steps, integrand, t, a, b, value)
        result = sp.factor(sp.simplify(sp.Add(*values)))
        if show and len(values) > 1:
            d.title("Add the pieces")
            d.chain(lhs, " + ".join(r"\left(" + sp.latex(v) + r"\right)" for v in values))
        if not noconds:
            result = (result, -sp.oo, True)
    else:
        expanded = sp.expand(sp.expand_trig(expression))
        if show and expanded != sp.expand(expression):
            d.note("Expand with the addition formulas so the table entries apply:")
            d.chain("f(" + sp.latex(t) + ")", expression, expanded)
        result = sp.laplace_transform(expanded, t, s, noconds=noconds)
        if noconds:
            result = sp.simplify(result)
        if show:
            d.show_steps(_steps.laplace_table_steps, expanded, t, s,
                         heading="Using the Laplace table")

    if show:
        d.section("Laplace transform")
        if noconds:
            d.result(lhs, result)
        else:
            transform, plane, conditions = result
            d.result(lhs, transform)
            d.math(r"\text{Converges for } \operatorname{Re}(" + sp.latex(s)
                   + r") > " + sp.latex(plane) + r",\quad \text{conditions: } "
                   + sp.latex(conditions))
    if evaluate_at is not None and show:
        transform = result if noconds else result[0]
        value = sp.simplify(transform.subs(s, evaluate_at))
        d.section(f"Value at ${sp.latex(s)} = {sp.latex(evaluate_at)}$")
        d.math(r"\int_0^\infty " + sp.latex(expression) + r"\,e^{-" + sp.latex(evaluate_at)
               + sp.latex(t) + r"}\, d" + sp.latex(t) + " = F(" + sp.latex(evaluate_at) + ")")
        d.chain("F(" + sp.latex(evaluate_at) + ")", value)
        if value.free_symbols == set() and not value.is_Rational:
            d.math(r"\approx " + sp.latex(sp.N(value, 6)))
        d.result("F(" + sp.latex(evaluate_at) + ")", value)
    return result


def inverse_laplace_transform(expression, transform_variable, variable, *, show=True):
    """Compute the inverse one-sided Laplace transform.

    With ``show=True`` the steps are displayed: the time-shift theorem for
    factors e^{-cs}, factoring the denominator, partial fractions (with the
    cover-up method for simple poles), completing the square for quadratic
    factors, and the table entry used for every term.
    """
    expression = sp.sympify(expression)
    result = sp.inverse_laplace_transform(expression, transform_variable, variable)
    if show:
        d.section("Transform")
        d.chain("F(" + sp.latex(transform_variable) + ")", expression)
        d.section("Step by step")
        d.show_steps(_steps.inverse_laplace_steps, expression, transform_variable, variable)
        d.section("Inverse Laplace transform")
        d.result("f(" + sp.latex(variable) + ")", result)
    return result


def _derivative_rules(order):
    """LaTeX of the derivative rules L{y^(k)} for k = 1..order."""
    rules = []
    for k in range(1, order + 1):
        terms = [f"s^{{{k}}}Y(s)" if k > 1 else "sY(s)"]
        for j in range(k):
            power = k - 1 - j
            s_part = "" if power == 0 else ("s" if power == 1 else f"s^{{{power}}}")
            terms.append(s_part + "y" + "'" * j + "(0)")
        rules.append(r"\mathcal{L}\{y" + "'" * k + r"\} = " + " - ".join(terms))
    return rules


def solve_ode_laplace(ode, function, variable, transform_variable, initial_conditions=None,
                      *, inverse=True, show=True):
    """Solve a linear ODE with constant coefficients using the Laplace transform.

    ``ode`` is an equation such as ``sp.Eq(y(t).diff(t, 2) + 2*y(t).diff(t) + 5*y(t), 0)``,
    ``function`` is ``y(t)`` and ``initial_conditions`` maps ``y(0)`` and
    ``y(t).diff(t).subs(t, 0)`` (and higher derivatives) to their values.
    Returns ``(Y(s), y(t))``; with ``inverse=False`` only ``Y(s)`` is solved
    for and ``y(t)`` is ``None``.
    """
    t, s = variable, transform_variable
    y_name = function.func
    Y = sp.Function(str(y_name).upper())(s)
    initial_conditions = dict(initial_conditions or {})
    equation = ode.lhs - ode.rhs if isinstance(ode, sp.Equality) else ode

    transformed = sp.laplace_transform(equation, t, s, noconds=True)
    transformed = transformed.subs(sp.LaplaceTransform(function, t, s), Y)
    with_values = sp.expand(transformed.subs(initial_conditions))
    Y_s = sp.factor(sp.solve(sp.Eq(with_values, 0), Y)[0])

    if show:
        order = max((derivative.derivative_count for derivative in equation.atoms(sp.Derivative)),
                    default=0)
        d.section("Differential equation")
        d.math(sp.latex(sp.Eq(ode.lhs, ode.rhs) if isinstance(ode, sp.Equality) else sp.Eq(ode, 0)))
        if initial_conditions:
            d.math(r",\quad ".join(sp.latex(key) + " = " + sp.latex(value)
                                   for key, value in initial_conditions.items()))
        d.section("Laplace transform of both sides")
        if order:
            d.note("Transform both sides with the derivative rules:")
            d.math(r",\qquad ".join(_derivative_rules(order)))
        d.math(sp.latex(transformed) + " = 0")
        d.note("Insert the initial conditions:")
        d.math(sp.latex(with_values) + " = 0")
        d.section("Solve for " + "$" + sp.latex(Y) + "$")
        d.note("Collect the $Y$ terms and solve:")
        collected = sp.collect(with_values, Y)
        d.math(sp.latex(collected) + " = 0")
        d.result(sp.latex(Y), Y_s)

    y_t = None
    if inverse:
        y_t = sp.inverse_laplace_transform(Y_s, s, t)
        if show:
            d.section("Inverse transform")
            d.show_steps(_steps.inverse_laplace_steps, Y_s, s, t)
            d.section("Solution")
            d.result(sp.latex(function), y_t)
    return Y_s, y_t
