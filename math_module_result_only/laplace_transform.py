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
