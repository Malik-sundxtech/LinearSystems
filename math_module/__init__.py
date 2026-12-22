"""Math helpers for the Linear Systems exam notebook.

One call does the whole calculation and displays it in sections, each with
its own heading: the input (original function, vector field, curve, ...),
the step-by-step working, and the boxed result. Every function takes the
keyword ``show=True``; pass ``show=False`` to get only the return value.
"""

from .complex_numbers import argument, harmonic_form, modulus
from .fourier_series import fourier_coefficients, fourier_series, integrate_pieces
from .fourier_transform import fourier_angular, fourier_time_shift
from .laplace_transform import inverse_laplace_transform, laplace_transform, solve_ode_laplace
from .linear_algebra import (
    cross_product, dot_product, fit_polynomial, polynomial_condition_system, rotate_vector,
    rotation_matrix_2d, solve_for,
)
from .numerical_methods import cumulative_trapezoid, euler_method, simpson_rule, trapezoidal_rule
from .parametric_curves import (
    acceleration, acceleration_components, arc_length, curvature, curvature_scan, graph_curvature, normal_acceleration, sampled_curvature, speed,
    tangential_acceleration, unit_normal, unit_tangent, vector_norm, velocity,
)
from .periods import fundamental_period
from .plotting import plot_function, plot_scalar_field
from .symbols import T, a, n, omega, s, t, x, y, z
from .vector_calculus import curl, divergence, gradient, laplacian, scalar_potential

__all__ = [
    "T", "a", "n", "omega", "s", "t", "x", "y", "z",
    "argument", "harmonic_form", "modulus",
    "fourier_angular", "fourier_time_shift", "fourier_coefficients", "fourier_series", "integrate_pieces",
    "inverse_laplace_transform", "laplace_transform", "solve_ode_laplace",
    "simpson_rule", "trapezoidal_rule", "fundamental_period",
    "cumulative_trapezoid", "euler_method",
    "curl", "divergence", "gradient", "laplacian", "scalar_potential",
    "acceleration", "acceleration_components", "arc_length", "curvature", "curvature_scan", "graph_curvature", "normal_acceleration",
    "sampled_curvature", "speed", "tangential_acceleration", "unit_normal",
    "unit_tangent", "vector_norm", "velocity",
    "fit_polynomial", "polynomial_condition_system", "rotation_matrix_2d",
    "cross_product", "dot_product", "rotate_vector", "solve_for",
    "plot_function", "plot_scalar_field",
]
