"""Reusable math helpers for the Linear Systems exam notebook."""

from .complex_numbers import argument, modulus
from .fourier_series import fourier_coefficients, integrate_pieces
from .fourier_transform import fourier_angular
from .laplace_transform import inverse_laplace_transform, laplace_transform, solve_ode_laplace
from .linear_algebra import fit_polynomial, polynomial_condition_system, rotation_matrix_2d
from .numerical_methods import (
    cumulative_trapezoid, euler_method, simpson_rule, trapezoidal_rule,
)
from .parametric_curves import (
    acceleration, curvature, graph_curvature, normal_acceleration,
    sampled_curvature, speed, tangential_acceleration, unit_normal,
    unit_tangent, vector_norm, velocity,
)
from .periods import fundamental_period
from .symbols import T, a, n, omega, s, t, x, y, z
from .vector_calculus import curl, divergence, gradient, laplacian, scalar_potential

__all__ = [
    "T", "a", "n", "omega", "s", "t", "x", "y", "z",
    "argument", "modulus",
    "fourier_angular", "fourier_coefficients", "integrate_pieces",
    "inverse_laplace_transform", "laplace_transform", "solve_ode_laplace",
    "simpson_rule", "trapezoidal_rule", "fundamental_period",
    "cumulative_trapezoid", "euler_method",
    "curl", "divergence", "gradient", "laplacian", "scalar_potential",
    "acceleration", "curvature", "graph_curvature", "normal_acceleration",
    "sampled_curvature", "speed", "tangential_acceleration", "unit_normal",
    "unit_tangent", "vector_norm", "velocity",
    "fit_polynomial", "polynomial_condition_system", "rotation_matrix_2d",
]
