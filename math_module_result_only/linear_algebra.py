"""Matrix helpers: plane rotations and polynomials fitted to boundary conditions."""

import sympy as sp


def rotation_matrix_2d(angle):
    """Return the matrix that rotates a 2D vector counterclockwise by ``angle``."""
    return sp.Matrix([
        [sp.cos(angle), -sp.sin(angle)],
        [sp.sin(angle), sp.cos(angle)],
    ])


def polynomial_condition_system(conditions, variable, degree):
    """Return ``A, b`` such that ``A*c = b`` for the coefficients of a polynomial.

    The polynomial is ``c_0 + c_1*x + ... + c_degree*x**degree``. Each condition
    is a tuple ``(order, point, value)``: the ``order``-th derivative of the
    polynomial equals ``value`` at ``point``.
    """
    basis = [variable**power for power in range(degree + 1)]
    matrix = sp.Matrix([
        [sp.diff(term, variable, order).subs(variable, point) for term in basis]
        for order, point, _ in conditions
    ])
    rhs = sp.Matrix([value for _, _, value in conditions])
    return matrix, rhs


def fit_polynomial(conditions, variable, degree):
    """Return the polynomial and its coefficients ``c_0, ..., c_degree``.

    Exactly ``degree + 1`` conditions are needed for a unique solution.
    """
    matrix, rhs = polynomial_condition_system(conditions, variable, degree)
    if matrix.rows != matrix.cols:
        raise ValueError("Give exactly degree + 1 conditions for a unique polynomial.")
    coefficients = sp.simplify(matrix.LUsolve(rhs))
    polynomial = sp.expand(sum(
        coefficient*variable**power
        for power, coefficient in enumerate(coefficients)
    ))
    return polynomial, coefficients
