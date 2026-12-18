"""Symbolic implementations of common numerical-calculus rules."""

import sympy as sp


def trapezoidal_rule(expression, variable, lower, upper, N):
    """Approximate a definite integral with the composite trapezoidal rule."""
    if N <= 0:
        raise ValueError("N must be a positive number of subintervals.")
    h_step = (upper - lower) / N
    interior = sum(
        expression.subs(variable, lower + j * h_step)
        for j in range(1, N)
    )
    return sp.simplify(h_step * (
        expression.subs(variable, lower) / 2
        + interior
        + expression.subs(variable, upper) / 2
    ))


def simpson_rule(expression, variable, lower, upper, N):
    """Approximate a definite integral with composite Simpson's 1/3 rule."""
    if N <= 0 or N % 2 != 0:
        raise ValueError("Simpson rule requires a positive even number of subintervals.")
    h_step = (upper - lower) / N
    weighted_sum = expression.subs(variable, lower) + expression.subs(variable, upper)
    weighted_sum += 4 * sum(
        expression.subs(variable, lower + j * h_step)
        for j in range(1, N, 2)
    )
    weighted_sum += 2 * sum(
        expression.subs(variable, lower + j * h_step)
        for j in range(2, N, 2)
    )
    return sp.simplify(h_step * weighted_sum / 3)
