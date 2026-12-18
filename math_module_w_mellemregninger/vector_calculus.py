"""Gradient, divergence, curl, Laplacian and scalar potential, with steps shown."""

import sympy as sp

from . import _display as d
from . import _steps


def _partial(expression, variable, order=1):
    """LaTeX for a partial derivative, for display only."""
    power = "" if order == 1 else f"^{{{order}}}"
    return (r"\frac{\partial" + power + "}{\\partial " + sp.latex(variable) + power
            + r"}\left(" + sp.latex(expression) + r"\right)")


def gradient_mellemregninger(scalar, coordinates, *, show=True):
    """Return the gradient of a scalar expression as a column vector."""
    result = sp.Matrix([sp.diff(scalar, variable) for variable in coordinates])
    if show:
        d.title("Gradient")
        d.chain(r"\nabla f", r"\begin{pmatrix}" + r" \\ ".join(_partial(scalar, v) for v in coordinates) + r"\end{pmatrix}")
        d.show_steps(lambda: [step for v in coordinates
                              if (step := _steps.derivative_step(scalar, v, partial=True))],
                     heading="Each partial derivative")
        d.result(r"\nabla f", result)
    return result


def divergence_mellemregninger(field, coordinates, *, show=True):
    """Return the divergence of a vector field."""
    if len(field) != len(coordinates):
        raise ValueError("The field and coordinate dimensions must match.")
    terms = [sp.diff(field[i], coordinates[i]) for i in range(len(coordinates))]
    result = sp.simplify(sum(terms))
    if show:
        d.title("Divergence")
        d.show_steps(lambda: [step for i in range(len(coordinates))
                              if (step := _steps.derivative_step(field[i], coordinates[i], partial=True))],
                     heading="Each partial derivative")
        d.chain(r"\nabla\cdot\mathbf{F}",
                " + ".join(_partial(field[i], coordinates[i])
                           for i in range(len(coordinates))),
                " + ".join(r"\left(" + sp.latex(term) + r"\right)" for term in terms))
        d.result(r"\nabla\cdot\mathbf{F}", result)
    return result


def curl_mellemregninger(field, coordinates, *, show=True):
    """Return the 3D curl of a vector field as a column vector."""
    if len(field) != 3 or len(coordinates) != 3:
        raise ValueError("Curl is defined here for three-dimensional fields only.")
    x, y, z = coordinates
    P, Q, R = field
    pairs = [((R, y), (Q, z)), ((P, z), (R, x)), ((Q, x), (P, y))]
    result = sp.Matrix([sp.diff(*a) - sp.diff(*b) for a, b in pairs])
    if show:
        d.title("Curl")
        d.chain(r"\mathbf{F}", sp.Matrix(field))
        d.math(r"\nabla\times\mathbf{F} = " + r"\begin{pmatrix}" + r" \\ ".join(
            _partial(*a) + " - " + _partial(*b) for a, b in pairs)
            + r"\end{pmatrix} = \begin{pmatrix}" + r" \\ ".join(
            r"\left(" + sp.latex(sp.diff(*a)) + r"\right) - \left(" + sp.latex(sp.diff(*b))
            + r"\right)" for a, b in pairs) + r"\end{pmatrix}")
        d.result(r"\nabla\times\mathbf{F}", result)
    return result


def laplacian_mellemregninger(scalar, coordinates, *, show=True):
    """Return the Laplacian, the sum of the unmixed second partial derivatives."""
    terms = [sp.diff(scalar, variable, 2) for variable in coordinates]
    result = sp.simplify(sum(terms))
    if show:
        d.title("Laplacian")
        d.show_steps(lambda: [step for v in coordinates for step in (
                                  _steps.derivative_step(scalar, v, partial=True),
                                  _steps.derivative_step(sp.diff(scalar, v), v, partial=True)) if step],
                     heading="First and second partial derivatives")
        d.chain(r"\nabla^2 f",
                " + ".join(_partial(scalar, v, 2) for v in coordinates),
                " + ".join(r"\left(" + sp.latex(term) + r"\right)" for term in terms))
        d.result(r"\nabla^2 f", result)
    return result


def scalar_potential_mellemregninger(field, coordinates, *, show=True):
    """Return a scalar field whose gradient is ``field`` (up to an added constant).

    Raises ValueError when the field is not conservative, i.e. when two mixed
    partial derivatives differ.
    """
    if len(field) != len(coordinates):
        raise ValueError("The field and coordinate dimensions must match.")
    if show:
        d.title("Scalar potential")
        d.chain(r"\mathbf{F}", sp.Matrix(field))
        d.note("Check that the field is conservative (equal mixed partials):")
    for i in range(len(coordinates)):
        for j in range(i + 1, len(coordinates)):
            left = sp.diff(field[i], coordinates[j])
            right = sp.diff(field[j], coordinates[i])
            equal = sp.simplify(left - right) == 0
            if show:
                d.math(r"\frac{\partial F_{" + str(i + 1) + r"}}{\partial "
                       + sp.latex(coordinates[j]) + "} = "
                       + sp.latex(left) + (r" \;=\; " if equal else r" \;\neq\; ")
                       + sp.latex(right) + r" = \frac{\partial F_{" + str(j + 1)
                       + r"}}{\partial " + sp.latex(coordinates[i]) + "}")
            if not equal:
                raise ValueError("The field is not conservative, so it has no scalar potential.")
    if show:
        d.note("Integrate one component at a time, keeping only the new terms:")
    potential = sp.S.Zero
    for index, (component, variable) in enumerate(zip(field, coordinates), start=1):
        remainder = sp.simplify(component - sp.diff(potential, variable))
        added = sp.integrate(remainder, variable)
        if show:
            d.math(r"F_{" + str(index) + r"} - \frac{\partial \phi}{\partial "
                   + sp.latex(variable) + "} = " + sp.latex(remainder)
                   + r"\;\Rightarrow\; \int " + (sp.latex(remainder) if remainder != 0 else "0")
                   + r"\, d" + sp.latex(variable) + " = " + sp.latex(added))
        potential += added
    result = sp.simplify(potential)
    if show:
        d.result(r"\phi", sp.latex(result) + " + C")
    return result
