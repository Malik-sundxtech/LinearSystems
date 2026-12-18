"""Math helpers for the Linear Systems exam notebook that display their steps.

Every function has the same arguments and return value as in
``math_module_result_only``, but its name ends in ``_mellemregninger``
(``argument`` becomes ``argument_mellemregninger``), and it takes an extra
keyword ``show=True``. When ``show`` is
true the intermediate steps (mellemregninger) and the result are displayed
with IPython; pass ``show=False`` to get only the return value.
"""

from .complex_numbers import argument_mellemregninger, modulus_mellemregninger
from .fourier_series import fourier_coefficients_mellemregninger, integrate_pieces_mellemregninger
from .fourier_transform import fourier_angular_mellemregninger
from .laplace_transform import inverse_laplace_transform_mellemregninger, laplace_transform_mellemregninger, solve_ode_laplace_mellemregninger
from .linear_algebra import fit_polynomial_mellemregninger, polynomial_condition_system_mellemregninger, rotation_matrix_2d_mellemregninger
from .numerical_methods import (
    cumulative_trapezoid_mellemregninger, euler_method_mellemregninger, simpson_rule_mellemregninger, trapezoidal_rule_mellemregninger,
)
from .parametric_curves import (
    acceleration_mellemregninger, curvature_mellemregninger, graph_curvature_mellemregninger, normal_acceleration_mellemregninger,
    sampled_curvature_mellemregninger, speed_mellemregninger, tangential_acceleration_mellemregninger, unit_normal_mellemregninger,
    unit_tangent_mellemregninger, vector_norm_mellemregninger, velocity_mellemregninger,
)
from .periods import fundamental_period_mellemregninger
from .symbols import T, a, n, omega, s, t, x, y, z
from .vector_calculus import curl_mellemregninger, divergence_mellemregninger, gradient_mellemregninger, laplacian_mellemregninger, scalar_potential_mellemregninger

__all__ = [
    "T", "a", "n", "omega", "s", "t", "x", "y", "z",
    "argument_mellemregninger", "modulus_mellemregninger",
    "fourier_angular_mellemregninger", "fourier_coefficients_mellemregninger", "integrate_pieces_mellemregninger",
    "inverse_laplace_transform_mellemregninger", "laplace_transform_mellemregninger", "solve_ode_laplace_mellemregninger",
    "simpson_rule_mellemregninger", "trapezoidal_rule_mellemregninger", "fundamental_period_mellemregninger",
    "cumulative_trapezoid_mellemregninger", "euler_method_mellemregninger",
    "curl_mellemregninger", "divergence_mellemregninger", "gradient_mellemregninger", "laplacian_mellemregninger", "scalar_potential_mellemregninger",
    "acceleration_mellemregninger", "curvature_mellemregninger", "graph_curvature_mellemregninger", "normal_acceleration_mellemregninger",
    "sampled_curvature_mellemregninger", "speed_mellemregninger", "tangential_acceleration_mellemregninger", "unit_normal_mellemregninger",
    "unit_tangent_mellemregninger", "vector_norm_mellemregninger", "velocity_mellemregninger",
    "fit_polynomial_mellemregninger", "polynomial_condition_system_mellemregninger", "rotation_matrix_2d_mellemregninger",
]
