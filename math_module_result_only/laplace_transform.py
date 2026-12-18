"""Laplace transform helpers wrapping SymPy's transform routines."""

import sympy as sp


def laplace_transform(expression, variable, transform_variable, *, noconds=True):
    """Compute the one-sided Laplace transform of an expression."""
    return sp.laplace_transform(
        expression, variable, transform_variable, noconds=noconds
    )


def inverse_laplace_transform(expression, transform_variable, variable):
    """Compute the inverse one-sided Laplace transform."""
    return sp.inverse_laplace_transform(expression, transform_variable, variable)


def solve_ode_laplace(ode, function, variable, transform_variable, initial_conditions=None,
                      *, inverse=True):
    """Solve a linear ODE with constant coefficients using the Laplace transform.

    ``ode`` is an equation such as ``sp.Eq(y(t).diff(t, 2) + 2*y(t).diff(t) + 5*y(t), 0)``,
    ``function`` is ``y(t)`` and ``initial_conditions`` maps ``y(0)`` and
    ``y(t).diff(t).subs(t, 0)`` (and higher derivatives) to their values.
    Returns ``(Y(s), y(t))``; with ``inverse=False`` ``y(t)`` is ``None``.
    """
    t, s = variable, transform_variable
    Y = sp.Function(str(function.func).upper())(s)
    equation = ode.lhs - ode.rhs if isinstance(ode, sp.Equality) else ode
    transformed = sp.laplace_transform(equation, t, s, noconds=True)
    transformed = transformed.subs(sp.LaplaceTransform(function, t, s), Y)
    with_values = sp.expand(transformed.subs(dict(initial_conditions or {})))
    Y_s = sp.factor(sp.solve(sp.Eq(with_values, 0), Y)[0])
    y_t = sp.inverse_laplace_transform(Y_s, s, t) if inverse else None
    return Y_s, y_t
