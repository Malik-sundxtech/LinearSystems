"""Laplace transform helpers wrapping SymPy's transform routines, with steps shown.

The answers are computed exactly as in ``math_module_result_only``. The
detailed steps (table rules, partial fractions with the cover-up method,
completing the square, the time-shift theorem) are built under a time limit
and skipped if they take too long.
"""

import sympy as sp

from . import _display as d
from . import _steps


def laplace_transform_mellemregninger(expression, variable, transform_variable, *, noconds=True, show=True):
    """Compute the one-sided Laplace transform of an expression."""
    expression = sp.sympify(expression)
    result = sp.laplace_transform(
        expression, variable, transform_variable, noconds=noconds
    )
    if show:
        lhs = "F(" + sp.latex(transform_variable) + ")"
        d.title("Laplace transform")
        d.chain("f(" + sp.latex(variable) + ")", expression)
        d.chain(lhs, sp.Integral(
            expression * sp.exp(-transform_variable * variable), (variable, 0, sp.oo)
        ))
        d.show_steps(_steps.laplace_table_steps, expression, variable, transform_variable,
                     heading="Step by step (Laplace table)")
        if noconds:
            d.result(lhs, result)
        else:
            transform, plane, conditions = result
            d.result(lhs, transform)
            d.math(r"\text{Converges for } \operatorname{Re}(" + sp.latex(transform_variable)
                   + r") > " + sp.latex(plane) + r",\quad \text{conditions: } "
                   + sp.latex(conditions))
    return result


def inverse_laplace_transform_mellemregninger(expression, transform_variable, variable, *, show=True):
    """Compute the inverse one-sided Laplace transform.

    With ``show=True`` the steps are displayed: the time-shift theorem for
    factors e^{-cs}, factoring the denominator, partial fractions (with the
    cover-up method for simple poles), completing the square for quadratic
    factors, and the table entry used for every term.
    """
    expression = sp.sympify(expression)
    result = sp.inverse_laplace_transform(expression, transform_variable, variable)
    if show:
        lhs = "f(" + sp.latex(variable) + ")"
        d.title("Inverse Laplace transform")
        d.chain("F(" + sp.latex(transform_variable) + ")", expression)
        d.show_steps(_steps.inverse_laplace_steps, expression, transform_variable, variable,
                     heading="Step by step")
        d.result(lhs, result)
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


def solve_ode_laplace_mellemregninger(ode, function, variable, transform_variable, initial_conditions=None,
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
        d.title("Solve the ODE with the Laplace transform")
        d.math(sp.latex(sp.Eq(ode.lhs, ode.rhs) if isinstance(ode, sp.Equality) else sp.Eq(ode, 0)))
        if initial_conditions:
            d.math(r",\quad ".join(sp.latex(key) + " = " + sp.latex(value)
                                   for key, value in initial_conditions.items()))
        if order:
            d.note("Transform both sides with the derivative rules:")
            d.math(r",\qquad ".join(_derivative_rules(order)))
        d.math(sp.latex(transformed) + " = 0")
        d.note("Insert the initial conditions:")
        d.math(sp.latex(with_values) + " = 0")
        d.note("Collect the $Y$ terms and solve:")
        collected = sp.collect(with_values, Y)
        d.math(sp.latex(collected) + " = 0")
        d.result(sp.latex(Y), Y_s)

    y_t = None
    if inverse:
        y_t = inverse_laplace_transform_mellemregninger(Y_s, s, t, show=show)
    return Y_s, y_t
