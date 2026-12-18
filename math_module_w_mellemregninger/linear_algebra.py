"""Matrix helpers: plane rotations and polynomials fitted to boundary conditions."""

import sympy as sp

from . import _display as d
from . import _steps


def rotation_matrix_2d_mellemregninger(angle, *, show=True):
    """Return the matrix that rotates a 2D vector counterclockwise by ``angle``."""
    matrix = sp.Matrix([
        [sp.cos(angle), -sp.sin(angle)],
        [sp.sin(angle), sp.cos(angle)],
    ])
    if show:
        theta = sp.Symbol("theta")
        d.title("2D rotation matrix")
        d.chain(r"R(\theta)", sp.Matrix([[sp.cos(theta), -sp.sin(theta)],
                                          [sp.sin(theta), sp.cos(theta)]]))
        d.math(r"\theta = " + sp.latex(angle))
        d.result("R(" + sp.latex(angle) + ")", matrix)
    return matrix


def _ascending(coefficients, powers):
    """LaTeX for c_0*x^0 + c_1*x^1 + ... in ascending order, skipping zero terms."""
    terms = []
    for coefficient, power in zip(coefficients, powers):
        term = coefficient*power
        if term != 0:
            terms.append(sp.latex(term))
    return " + ".join(terms).replace("+ -", "- ") or "0"


def _condition_label(order, point, value, variable):
    """LaTeX for one condition such as p''(1) = 3."""
    return "p" + "'" * order + "(" + sp.latex(point) + ") = " + sp.latex(value)


def polynomial_condition_system_mellemregninger(conditions, variable, degree, *, show=True):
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
    if show:
        coefficients = sp.symbols(f"c_0:{degree + 1}")
        polynomial = sum(c*variable**k for k, c in enumerate(coefficients))
        d.title("Condition system for the polynomial")
        basis = [variable**k for k in range(degree + 1)]
        d.chain("p(" + sp.latex(variable) + ")", _ascending(coefficients, basis))
        for row, (order, point, value) in enumerate(conditions):
            derivative = _ascending(coefficients, [sp.diff(b, variable, order) for b in basis])
            d.math(_condition_label(order, point, value, variable) + r"\;\Rightarrow\; "
                   + _ascending(coefficients, list(matrix.row(row)))
                   + " = " + sp.latex(value)
                   + (r"\qquad \left(p" + "'" * order + "(" + sp.latex(variable) + ") = "
                      + derivative + r"\right)" if order else ""))
        d.math(sp.latex(matrix) + sp.latex(sp.Matrix(coefficients)) + " = " + sp.latex(rhs))
    return matrix, rhs


def fit_polynomial_mellemregninger(conditions, variable, degree, *, show=True):
    """Return the polynomial and its coefficients ``c_0, ..., c_degree``.

    Exactly ``degree + 1`` conditions are needed for a unique solution.
    """
    matrix, rhs = polynomial_condition_system_mellemregninger(conditions, variable, degree, show=show)
    if matrix.rows != matrix.cols:
        raise ValueError("Give exactly degree + 1 conditions for a unique polynomial.")
    coefficients = sp.simplify(matrix.LUsolve(rhs))
    polynomial = sp.expand(sum(
        coefficient*variable**power
        for power, coefficient in enumerate(coefficients)
    ))
    if show:
        names = sp.symbols(f"c_0:{degree + 1}")
        reduction = d.limited(_steps.row_reduction_steps, matrix, rhs)
        if reduction is not None:
            d.note("Solve $A\\mathbf{c} = \\mathbf{b}$ by row reduction (Gauss-Jordan):")
            d.steps(reduction[0])
            d.note("Read the coefficients from the last column:")
        else:
            d.note("Solve $A\\mathbf{c} = \\mathbf{b}$ (LU decomposition):")
        for name, value in zip(names, coefficients):
            d.chain(name, value)
        d.result("p(" + sp.latex(variable) + ")", polynomial)
    return polynomial, coefficients
