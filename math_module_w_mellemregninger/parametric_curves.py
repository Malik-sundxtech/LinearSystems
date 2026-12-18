"""Velocity, speed, tangent, normal and curvature of parametric curves, with steps.

The displayed steps are objects the result-only versions compute anyway
(derivatives, dot and cross products), so no extra heavy work is done.
"""

import numpy as np
import sympy as sp

from . import _display as d
from . import _steps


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


def _norm(column):
    """Return (squared length, length) of a real-valued column vector."""
    squared = sp.factor(sp.trigsimp(sp.expand(column.dot(column))))
    return squared, sp.sqrt(squared)


_AXES = ("x", "y", "z")


def _component_steps(vector, variable, order):
    """Derivative-rule lines for every component of ``vector`` (one derivative more)."""
    names = [f"{axis}{chr(39) * (order + 1)}({sp.latex(variable)})" for axis in _AXES[:len(vector)]]
    return _steps.vector_derivative_steps(list(vector), variable, names)


def _p(variable, order=0):
    return r"\mathbf{p}" + "'" * order + "(" + sp.latex(variable) + ")"


def vector_norm_mellemregninger(vector, *, show=True):
    """Return the Euclidean length sqrt(v . v) of a real-valued vector."""
    column = _column(vector)
    squared, length = _norm(column)
    if show:
        d.title("Vector length")
        d.math(r"|\mathbf{v}| = \sqrt{" + " + ".join(
            r"\left(" + sp.latex(c) + r"\right)^2" for c in column) + "}"
            + r" = \sqrt{" + sp.latex(squared) + "}")
        d.result(r"|\mathbf{v}|", length)
    return length


def velocity_mellemregninger(curve, variable, *, show=True):
    """Return the velocity vector p'(t) of a parametric curve p(t)."""
    curve = _column(curve)
    result = sp.diff(curve, variable).applyfunc(sp.trigsimp)
    if show:
        d.title("Velocity")
        d.chain(_p(variable), curve)
        d.show_steps(_component_steps, curve, variable, 0, heading="Differentiate each component")
        d.result(_p(variable, 1), result)
    return result


def acceleration_mellemregninger(curve, variable, *, show=True):
    """Return the acceleration vector p''(t) of a parametric curve p(t)."""
    curve = _column(curve)
    first = sp.diff(curve, variable).applyfunc(sp.trigsimp)
    result = sp.diff(curve, variable, 2).applyfunc(sp.trigsimp)
    if show:
        d.title("Acceleration")
        d.chain(_p(variable), curve)
        d.chain(_p(variable, 1), first)
        d.show_steps(_component_steps, first, variable, 1, heading="Differentiate each component again")
        d.result(_p(variable, 2), result)
    return result


def speed_mellemregninger(curve, variable, *, show=True):
    """Return the speed |p'(t)|."""
    first = velocity_mellemregninger(curve, variable, show=False)
    squared, result = _norm(first)
    if show:
        d.title("Speed")
        d.chain(_p(variable, 1), first)
        d.chain(r"|" + _p(variable, 1) + "|",
                r"\sqrt{" + " + ".join(_steps.P(c) + "^2" for c in first) + "}",
                r"\sqrt{" + sp.latex(squared) + "}")
        d.result(r"|" + _p(variable, 1) + "|", result)
    return result


def unit_tangent_mellemregninger(curve, variable, *, show=True):
    """Return the unit tangent vector T = p'(t) / |p'(t)|."""
    first = velocity_mellemregninger(curve, variable, show=False)
    _, length = _norm(first)
    result = sp.simplify(first / length)
    if show:
        d.title("Unit tangent")
        d.chain(_p(variable, 1), first)
        d.chain(r"|" + _p(variable, 1) + "|", length)
        d.chain(r"\mathbf{T}", r"\frac{" + _p(variable, 1) + "}{|" + _p(variable, 1) + "|}",
                r"\frac{1}{" + sp.latex(length) + "}" + sp.latex(first))
        d.result(r"\mathbf{T}", result)
    return result


def curvature_mellemregninger(curve, variable, *, show=True):
    """Return kappa = |p' x p''| / |p'|^3 for a 2D or 3D curve."""
    first = _space_vector(velocity_mellemregninger(curve, variable, show=False))
    second = _space_vector(acceleration_mellemregninger(curve, variable, show=False))
    cross = first.cross(second)
    _, cross_length = _norm(cross)
    _, speed_value = _norm(first)
    result = sp.simplify(cross_length / speed_value**3)
    if show:
        d.title("Curvature")
        d.math(r"\kappa = \frac{|\mathbf{p}' \times \mathbf{p}''|}{|\mathbf{p}'|^3}")
        d.chain(_p(variable, 1), first)
        d.chain(_p(variable, 2), second)
        d.math(_steps.cross_product_steps(first, second, r"\mathbf{p}'", r"\mathbf{p}''"))
        d.chain(r"\mathbf{p}' \times \mathbf{p}''", cross)
        d.chain(r"|\mathbf{p}' \times \mathbf{p}''|", cross_length)
        d.chain(r"|\mathbf{p}'|", speed_value)
        d.chain(r"\kappa", r"\frac{" + sp.latex(cross_length) + "}{\\left("
                + sp.latex(speed_value) + r"\right)^3}")
        d.result(r"\kappa", result)
    return result


def unit_normal_mellemregninger(curve, variable, *, show=True):
    """Return the principal unit normal N, which points toward the centre of curvature.

    For a plane curve, N is the unit tangent turned 90 degrees toward the side
    the curve bends to. For a space curve, N = (a - a_T*T) / a_N. N is undefined
    where the curvature is zero, for example at inflection points.
    """
    first = velocity_mellemregninger(curve, variable, show=False)
    second = acceleration_mellemregninger(curve, variable, show=False)
    if show:
        d.title("Principal unit normal")
        d.chain(_p(variable, 1), first)
        d.chain(_p(variable, 2), second)
    if first.rows == 2:
        tangent = unit_tangent_mellemregninger(curve, variable, show=False)
        z_cross = sp.factor(sp.trigsimp(first[0]*second[1] - first[1]*second[0]))
        turning = sp.sign(z_cross)
        result = turning*sp.Matrix([-tangent[1], tangent[0]])
        if show:
            d.chain(r"\mathbf{T}", tangent)
            d.chain(r"x'y'' - y'x''", z_cross)
            d.note("Turn $\\mathbf{T}$ by 90° toward the side the curve bends to "
                   "(sign of $x'y'' - y'x''$):")
            d.chain(r"\mathbf{N}", sp.latex(turning) + r"\begin{pmatrix} -T_2 \\ T_1 \end{pmatrix}")
            d.result(r"\mathbf{N}", result)
        return result
    _, speed_value = _norm(first)
    cross = first.cross(second)
    _, cross_length = _norm(cross)
    dot = first.dot(second)
    result = sp.simplify(
        (speed_value**2*second - dot*first) / (speed_value*cross_length)
    )
    if show:
        d.chain(r"|\mathbf{p}'|", speed_value)
        d.chain(r"\mathbf{p}'\cdot\mathbf{p}''", dot)
        d.chain(r"|\mathbf{p}' \times \mathbf{p}''|", cross_length)
        d.math(r"\mathbf{N} = \frac{|\mathbf{p}'|^2\,\mathbf{p}'' - (\mathbf{p}'\cdot"
               r"\mathbf{p}'')\,\mathbf{p}'}{|\mathbf{p}'|\,|\mathbf{p}'\times\mathbf{p}''|}")
        d.result(r"\mathbf{N}", result)
    return result


def tangential_acceleration_mellemregninger(velocity_vector, acceleration_vector, *, show=True):
    """Return a_T = (v . a) / |v|, the part of a that changes the speed."""
    velocity_vector = _column(velocity_vector)
    acceleration_vector = _column(acceleration_vector)
    dot = velocity_vector.dot(acceleration_vector)
    _, length = _norm(velocity_vector)
    result = sp.simplify(dot / length)
    if show:
        d.title("Tangential acceleration")
        d.math(r"a_T = \frac{\mathbf{v}\cdot\mathbf{a}}{|\mathbf{v}|}")
        d.chain(r"\mathbf{v}\cdot\mathbf{a}", dot)
        d.chain(r"|\mathbf{v}|", length)
        d.result("a_T", result)
    return result


def normal_acceleration_mellemregninger(velocity_vector, acceleration_vector, *, show=True):
    """Return a_N = |v x a| / |v|, the part of a that changes the direction."""
    velocity_vector = _space_vector(velocity_vector)
    acceleration_vector = _space_vector(acceleration_vector)
    cross = velocity_vector.cross(acceleration_vector)
    _, cross_length = _norm(cross)
    _, length = _norm(velocity_vector)
    result = sp.simplify(cross_length / length)
    if show:
        d.title("Normal acceleration")
        d.math(r"a_N = \frac{|\mathbf{v}\times\mathbf{a}|}{|\mathbf{v}|}")
        d.math(_steps.cross_product_steps(velocity_vector, acceleration_vector, r"\mathbf{v}", r"\mathbf{a}"))
        d.chain(r"\mathbf{v}\times\mathbf{a}", cross)
        d.chain(r"|\mathbf{v}\times\mathbf{a}|", cross_length)
        d.chain(r"|\mathbf{v}|", length)
        d.result("a_N", result)
    return result


def graph_curvature_mellemregninger(function, variable, *, show=True):
    """Return kappa = |f''| / (1 + f'^2)^(3/2) for the graph of y = f(x)."""
    first = sp.diff(function, variable)
    second = sp.diff(function, variable, 2)
    result = sp.simplify(sp.Abs(second) / (1 + first**2)**sp.Rational(3, 2))
    if show:
        v = sp.latex(variable)
        d.title("Curvature of a graph")
        d.math(r"\kappa = \frac{|f''(" + v + r")|}{\left(1 + f'(" + v + r")^2\right)^{3/2}}")
        d.show_steps(lambda: [step for step in (_steps.derivative_step(function, variable),
                                                 _steps.derivative_step(first, variable)) if step],
                     heading="Differentiate")
        d.chain("f'(" + v + ")", first)
        d.chain("f''(" + v + ")", second)
        d.chain(r"\kappa", r"\frac{\left|" + sp.latex(second) + r"\right|}{\left(1 + \left("
                + sp.latex(first) + r"\right)^2\right)^{3/2}}")
        d.result(r"\kappa", result)
    return result


def sampled_curvature_mellemregninger(velocities, accelerations, *, show=True):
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
    speeds = np.linalg.norm(velocities, axis=-1)
    result = cross_length / speeds**3
    if show:
        d.title("Curvature from samples")
        d.math(r"\kappa_k = \frac{|\mathbf{v}_k \times \mathbf{a}_k|}{|\mathbf{v}_k|^3}")
        if result.ndim == 1:
            rows = [[str(k), f"{cross_length[k]:.6g}", f"{speeds[k]:.6g}", f"{result[k]:.6g}"]
                    for k in range(result.size)]
            if len(rows) > 12:
                rows = rows[:11] + [[r"\vdots"] * 4] + rows[-1:]
            d.math(r"\begin{array}{cccc} k & |\mathbf{v}\times\mathbf{a}| & |\mathbf{v}| & "
                   r"\kappa \\ \hline " + r" \\ ".join(" & ".join(r) for r in rows)
                   + r"\end{array}")
        else:
            d.result(r"\kappa", f"{float(result):.6g}")
    return result
