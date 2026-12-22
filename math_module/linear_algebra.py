"""Matrix helpers: plane rotations and polynomials fitted to boundary conditions."""

import sympy as sp

from . import _display as d
from . import _steps


def rotation_matrix_2d(angle, *, show=True):
    """Return the matrix that rotates a 2D vector counterclockwise by ``angle``."""
    matrix = sp.Matrix([
        [sp.cos(angle), -sp.sin(angle)],
        [sp.sin(angle), sp.cos(angle)],
    ])
    if show:
        theta = sp.Symbol("theta")
        d.section("Angle")
        d.math(r"\theta = " + sp.latex(angle))
        d.section("Formula")
        d.chain(r"R(\theta)", sp.Matrix([[sp.cos(theta), -sp.sin(theta)],
                                          [sp.sin(theta), sp.cos(theta)]]))
        d.section("Rotation matrix")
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


def polynomial_condition_system(conditions, variable, degree, *, show=True):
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
        d.section("Polynomial and conditions")
        basis = [variable**k for k in range(degree + 1)]
        d.chain("p(" + sp.latex(variable) + ")", _ascending(coefficients, basis))
        d.math(r",\qquad ".join(_condition_label(o, p, v, variable) for o, p, v in conditions))
        d.section("Insert each condition")
        for row, (order, point, value) in enumerate(conditions):
            derivative = _ascending(coefficients, [sp.diff(b, variable, order) for b in basis])
            d.math(_condition_label(order, point, value, variable) + r"\;\Rightarrow\; "
                   + _ascending(coefficients, list(matrix.row(row)))
                   + " = " + sp.latex(value)
                   + (r"\qquad \left(p" + "'" * order + "(" + sp.latex(variable) + ") = "
                      + derivative + r"\right)" if order else ""))
        d.section("Linear system")
        d.math(sp.latex(matrix) + sp.latex(sp.Matrix(coefficients)) + " = " + sp.latex(rhs))
    return matrix, rhs


def fit_polynomial(conditions, variable, degree, *, show=True):
    """Return the polynomial and its coefficients ``c_0, ..., c_degree``.

    Exactly ``degree + 1`` conditions are needed for a unique solution.
    """
    matrix, rhs = polynomial_condition_system(conditions, variable, degree, show=show)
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
        d.section("Solve the system")
        if reduction is not None:
            d.note("Solve $A\\mathbf{c} = \\mathbf{b}$ by row reduction (Gauss-Jordan):")
            d.steps(reduction[0])
            d.note("Read the coefficients from the last column:")
        else:
            d.note("Solve $A\\mathbf{c} = \\mathbf{b}$ (LU decomposition):")
        for name, value in zip(names, coefficients):
            d.chain(name, value)
        d.section("Polynomial")
        d.result("p(" + sp.latex(variable) + ")", polynomial)
    return polynomial, coefficients


def _col(vector):
    column = sp.Matrix(vector)
    return column if column.cols == 1 else column.T


def dot_product(a_vector, b_vector, *, names=(r"\mathbf{a}", r"\mathbf{b}"), show=True):
    """Return the dot product a . b; says when the vectors are perpendicular."""
    a_col, b_col = _col(a_vector), _col(b_vector)
    products = [sp.expand(p * q) for p, q in zip(a_col, b_col)]
    result = sp.simplify(sum(products))
    if show:
        A, B = names
        d.section("Vectors")
        d.chain(A, a_col)
        d.chain(B, b_col)
        d.section("Step by step")
        d.chain(A + r"\cdot " + B, " + ".join(
            r"\left(" + sp.latex(p) + r"\right)\left(" + sp.latex(q) + r"\right)"
            for p, q in zip(a_col, b_col)), " + ".join(
            r"\left(" + sp.latex(p) + r"\right)" for p in products))
        d.section("Dot product")
        d.result(A + r"\cdot " + B, result)
        if result == 0:
            d.note(f"The dot product is zero, so ${A} \\perp {B}$.")
    return result


def cross_product(a_vector, b_vector, *, names=(r"\mathbf{a}", r"\mathbf{b}"), show=True):
    """Return the 3D cross product a x b (2D vectors get z = 0)."""
    a_col, b_col = _col(a_vector), _col(b_vector)
    if a_col.rows == 2:
        a_col = a_col.col_join(sp.Matrix([0]))
    if b_col.rows == 2:
        b_col = b_col.col_join(sp.Matrix([0]))
    result = a_col.cross(b_col)
    if show:
        A, B = names
        d.section("Vectors")
        d.chain(A, a_col)
        d.chain(B, b_col)
        d.section("Step by step")
        d.math(_steps.cross_product_steps(a_col, b_col, A, B))
        d.section("Cross product")
        d.result(A + r"\times " + B, result)
    return result


def rotate_vector(vector, angle, *, show=True):
    """Return R(angle) * vector for a 2D vector.

    Use ``-angle`` to go from global to local coordinates, since
    R(-phi) = R(phi)^T.
    """
    column = _col(vector)
    matrix = rotation_matrix_2d(angle, show=False)
    result = (matrix * column).applyfunc(sp.simplify)
    if show:
        d.section("Vector and angle")
        d.chain(r"\mathbf{v}", column)
        d.math(r"\theta = " + sp.latex(angle))
        d.section("Step by step")
        if sp.sympify(angle).could_extract_minus_sign():
            d.math(r"R(" + sp.latex(angle) + r") = R(" + sp.latex(-angle) + r")^T")
        d.math(r"R(\theta)\,\mathbf{v} = " + sp.latex(matrix) + sp.latex(column))
        d.section("Rotated vector")
        d.result(r"R(\theta)\,\mathbf{v}", result)
    return result


def solve_for(expressions, values, unknowns, *, show=True):
    """Solve ``expressions[i] = values[i]`` for the ``unknowns``.

    Returns a dict ``{unknown: solution}``. When there are several solutions,
    the first one SymPy returns is used.
    """
    expressions = list(sp.Matrix(expressions)) if not isinstance(expressions, (list, tuple)) else list(expressions)
    values = list(values)
    equations = [sp.Eq(e, v) for e, v in zip(expressions, values)]
    solutions = sp.solve(equations, list(unknowns), dict=True)
    if not solutions:
        raise ValueError("No solution found.")
    result = solutions[0]
    if show:
        d.section("Equations")
        for equation in equations:
            d.math(sp.latex(equation))
        d.section("Solution")
        for unknown in unknowns:
            d.result(sp.latex(unknown), result[unknown])
    return result
