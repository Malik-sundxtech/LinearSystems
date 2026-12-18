"""Reusable gradient, divergence, and curl operations for SymPy fields."""

import sympy as sp


def gradient(scalar, coordinates):
    """Return the gradient of a scalar expression as a column vector."""
    return sp.Matrix([sp.diff(scalar, variable) for variable in coordinates])


def divergence(field, coordinates):
    """Return the divergence of a vector field."""
    if len(field) != len(coordinates):
        raise ValueError("The field and coordinate dimensions must match.")
    return sp.simplify(sum(
        sp.diff(field[index], coordinates[index])
        for index in range(len(coordinates))
    ))


def curl(field, coordinates):
    """Return the 3D curl of a vector field as a column vector."""
    if len(field) != 3 or len(coordinates) != 3:
        raise ValueError("Curl is defined here for three-dimensional fields only.")
    x, y, z = coordinates
    P, Q, R = field
    return sp.Matrix([
        sp.diff(R, y) - sp.diff(Q, z),
        sp.diff(P, z) - sp.diff(R, x),
        sp.diff(Q, x) - sp.diff(P, y),
    ])
