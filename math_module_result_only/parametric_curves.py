"""Helpers for velocity, speed, tangent, normal, and curvature of parametric curves."""

import numpy as np
import sympy as sp


def _column(vector):
    """Return a vector as a SymPy column matrix."""
    column = sp.Matrix(vector)
    return column if column.cols == 1 else column.T


def _space_vector(vector):
    """Embed a 2D vector in 3D (z = 0) so that cross products are defined."""
    column = _column(vector)
    if column.rows == 2:
        return column.col_join(sp.Matrix([0]))
    if column.rows == 3:
        return column
    raise ValueError("Only 2D and 3D vectors are supported.")


def vector_norm(vector):
    """Return the Euclidean length sqrt(v . v) of a real-valued vector."""
    column = _column(vector)
    return sp.sqrt(sp.factor(sp.trigsimp(sp.expand(column.dot(column)))))


def velocity(curve, variable):
    """Return the velocity vector p'(t) of a parametric curve p(t)."""
    return sp.diff(_column(curve), variable).applyfunc(sp.trigsimp)


def acceleration(curve, variable):
    """Return the acceleration vector p''(t) of a parametric curve p(t)."""
    return sp.diff(_column(curve), variable, 2).applyfunc(sp.trigsimp)


def speed(curve, variable):
    """Return the speed |p'(t)|."""
    return vector_norm(velocity(curve, variable))


def unit_tangent(curve, variable):
    """Return the unit tangent vector T = p'(t) / |p'(t)|."""
    return sp.simplify(velocity(curve, variable) / speed(curve, variable))


def curvature(curve, variable):
    """Return kappa = |p' x p''| / |p'|^3 for a 2D or 3D curve."""
    first = _space_vector(velocity(curve, variable))
    second = _space_vector(acceleration(curve, variable))
    return sp.simplify(vector_norm(first.cross(second)) / vector_norm(first)**3)


def unit_normal(curve, variable):
    """Return the principal unit normal N, which points toward the centre of curvature.

    For a plane curve, N is the unit tangent turned 90 degrees toward the side
    the curve bends to. For a space curve, N = (a - a_T*T) / a_N. N is undefined
    where the curvature is zero, for example at inflection points.
    """
    first = velocity(curve, variable)
    second = acceleration(curve, variable)
    if first.rows == 2:
        tangent = unit_tangent(curve, variable)
        turning = sp.sign(sp.factor(sp.trigsimp(
            first[0]*second[1] - first[1]*second[0]
        )))
        return turning*sp.Matrix([-tangent[1], tangent[0]])
    speed_value = vector_norm(first)
    cross_length = vector_norm(first.cross(second))
    return sp.simplify(
        (speed_value**2*second - first.dot(second)*first)
        / (speed_value*cross_length)
    )


def tangential_acceleration(velocity_vector, acceleration_vector):
    """Return a_T = (v . a) / |v|, the part of a that changes the speed."""
    velocity_vector = _column(velocity_vector)
    acceleration_vector = _column(acceleration_vector)
    return sp.simplify(velocity_vector.dot(acceleration_vector) / vector_norm(velocity_vector))


def normal_acceleration(velocity_vector, acceleration_vector):
    """Return a_N = |v x a| / |v|, the part of a that changes the direction."""
    velocity_vector = _space_vector(velocity_vector)
    acceleration_vector = _space_vector(acceleration_vector)
    return sp.simplify(
        vector_norm(velocity_vector.cross(acceleration_vector)) / vector_norm(velocity_vector)
    )


def graph_curvature(function, variable):
    """Return kappa = |f''| / (1 + f'^2)^(3/2) for the graph of y = f(x)."""
    first = sp.diff(function, variable)
    second = sp.diff(function, variable, 2)
    return sp.simplify(sp.Abs(second) / (1 + first**2)**sp.Rational(3, 2))


def sampled_curvature(velocities, accelerations):
    """Return kappa = |v x a| / |v|^3 for rows of sampled 2D or 3D vectors."""
    velocities = np.asarray(velocities, dtype=float)
    accelerations = np.asarray(accelerations, dtype=float)
    if velocities.shape != accelerations.shape:
        raise ValueError("Velocity and acceleration samples must have the same shape.")
    if velocities.shape[-1] == 2:
        cross_length = np.abs(
            velocities[..., 0]*accelerations[..., 1]
            - velocities[..., 1]*accelerations[..., 0]
        )
    elif velocities.shape[-1] == 3:
        cross_length = np.linalg.norm(np.cross(velocities, accelerations), axis=-1)
    else:
        raise ValueError("Only 2D and 3D samples are supported.")
    return cross_length / np.linalg.norm(velocities, axis=-1)**3
