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


def laplacian(scalar, coordinates):
    """Return the Laplacian, the sum of the unmixed second partial derivatives."""
    return sp.simplify(sum(sp.diff(scalar, variable, 2) for variable in coordinates))


def scalar_potential(field, coordinates):
    """Return a scalar field whose gradient is ``field`` (up to an added constant).

    Raises ValueError when the field is not conservative, i.e. when two mixed
    partial derivatives differ.
    """
    if len(field) != len(coordinates):
        raise ValueError("The field and coordinate dimensions must match.")
    for i in range(len(coordinates)):
        for j in range(i + 1, len(coordinates)):
            mixed_difference = sp.diff(field[i], coordinates[j]) - sp.diff(field[j], coordinates[i])
            if sp.simplify(mixed_difference) != 0:
                raise ValueError("The field is not conservative, so it has no scalar potential.")
    potential = sp.S.Zero
    for component, variable in zip(field, coordinates):
        remainder = sp.simplify(component - sp.diff(potential, variable))
        potential += sp.integrate(remainder, variable)
    return sp.simplify(potential)
