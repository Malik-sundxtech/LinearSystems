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


def _show_at(label, expression, variable, at):
    """Show ``label(at) = value`` (and a decimal value when it helps)."""
    value = sp.simplify(sp.sympify(expression).subs(variable, at))
    d.section(f"At ${sp.latex(variable)} = {sp.latex(at)}$")
    if isinstance(value, sp.MatrixBase) or value.free_symbols or value.is_Rational:
        d.result(label + "(" + sp.latex(at) + ")", value)
    else:
        d.result(label + "(" + sp.latex(at) + ")", sp.latex(value) + r" \approx " + sp.latex(sp.N(value, 4)))
    return value


def _p(variable, order=0):
    return r"\mathbf{p}" + "'" * order + "(" + sp.latex(variable) + ")"


def vector_norm(vector, *, show=True):
    """Return the Euclidean length sqrt(v . v) of a real-valued vector."""
    column = _column(vector)
    squared, length = _norm(column)
    if show:
        d.section("Vector")
        d.chain(r"\mathbf{v}", column)
        d.section("Step by step")
        d.math(r"|\mathbf{v}| = \sqrt{" + " + ".join(
            r"\left(" + sp.latex(c) + r"\right)^2" for c in column) + "}"
            + r" = \sqrt{" + sp.latex(squared) + "}")
        d.section("Vector length")
        d.result(r"|\mathbf{v}|", length)
    return length


def velocity(curve, variable, *, show=True):
    """Return the velocity vector p'(t) of a parametric curve p(t)."""
    curve = _column(curve)
    result = sp.diff(curve, variable).applyfunc(sp.trigsimp)
    if show:
        d.section("Curve")
        d.chain(_p(variable), curve)
        d.section("Step by step")
        d.show_steps(_component_steps, curve, variable, 0, heading="Differentiate each component")
        d.section("Velocity")
        d.result(_p(variable, 1), result)
    return result


def acceleration(curve, variable, *, show=True):
    """Return the acceleration vector p''(t) of a parametric curve p(t)."""
    curve = _column(curve)
    first = sp.diff(curve, variable).applyfunc(sp.trigsimp)
    result = sp.diff(curve, variable, 2).applyfunc(sp.trigsimp)
    if show:
        d.section("Curve")
        d.chain(_p(variable), curve)
        d.section("Step by step")
        d.chain(_p(variable, 1), first)
        d.show_steps(_component_steps, first, variable, 1, heading="Differentiate each component again")
        d.section("Acceleration")
        d.result(_p(variable, 2), result)
    return result


def speed(curve, variable, *, show=True):
    """Return the speed |p'(t)|."""
    first = velocity(curve, variable, show=False)
    squared, result = _norm(first)
    if show:
        d.section("Curve")
        d.chain(_p(variable), _column(curve))
        d.section("Step by step")
        d.chain(_p(variable, 1), first)
        d.chain(r"|" + _p(variable, 1) + "|",
                r"\sqrt{" + " + ".join(_steps.P(c) + "^2" for c in first) + "}",
                r"\sqrt{" + sp.latex(squared) + "}")
        d.section("Speed")
        d.result(r"|" + _p(variable, 1) + "|", result)
    return result


def unit_tangent(curve, variable, *, show=True):
    """Return the unit tangent vector T = p'(t) / |p'(t)|."""
    first = velocity(curve, variable, show=False)
    _, length = _norm(first)
    result = sp.simplify(first / length)
    if show:
        d.section("Curve")
        d.chain(_p(variable), _column(curve))
        d.section("Step by step")
        d.chain(_p(variable, 1), first)
        d.chain(r"|" + _p(variable, 1) + "|", length)
        d.chain(r"\mathbf{T}", r"\frac{" + _p(variable, 1) + "}{|" + _p(variable, 1) + "|}",
                r"\frac{1}{" + sp.latex(length) + "}" + sp.latex(first))
        d.section("Unit tangent")
        d.result(r"\mathbf{T}", result)
    return result


def curvature(curve, variable, *, at=None, show=True):
    """Return kappa = |p' x p''| / |p'|^3 for a 2D or 3D curve.

    ``at`` also shows the curvature at that parameter value.
    """
    first = _space_vector(velocity(curve, variable, show=False))
    second = _space_vector(acceleration(curve, variable, show=False))
    cross = first.cross(second)
    _, cross_length = _norm(cross)
    _, speed_value = _norm(first)
    result = sp.simplify(cross_length / speed_value**3)
    if show:
        d.section("Curve")
        d.chain(_p(variable), _column(curve))
        d.section("Step by step")
        d.math(r"\kappa = \frac{|\mathbf{p}' \times \mathbf{p}''|}{|\mathbf{p}'|^3}")
        d.chain(_p(variable, 1), first)
        d.chain(_p(variable, 2), second)
        d.math(_steps.cross_product_steps(first, second, r"\mathbf{p}'", r"\mathbf{p}''"))
        d.chain(r"\mathbf{p}' \times \mathbf{p}''", cross)
        d.chain(r"|\mathbf{p}' \times \mathbf{p}''|", cross_length)
        d.chain(r"|\mathbf{p}'|", speed_value)
        d.chain(r"\kappa", r"\frac{" + sp.latex(cross_length) + "}{\\left("
                + sp.latex(speed_value) + r"\right)^3}")
        d.section("Curvature")
        d.result(r"\kappa", result)
        if at is not None:
            first_at, second_at = first.subs(variable, at), second.subs(variable, at)
            cross_at = first_at.cross(second_at)
            d.section(f"At ${sp.latex(variable)} = {sp.latex(at)}$")
            d.chain(r"\mathbf{p}'(" + sp.latex(at) + ")", first_at)
            d.chain(r"\mathbf{p}''(" + sp.latex(at) + ")", second_at)
            d.chain(r"\mathbf{p}'(" + sp.latex(at) + r") \times \mathbf{p}''(" + sp.latex(at) + ")", cross_at)
            value = sp.simplify(result.subs(variable, at))
            d.chain(r"\kappa(" + sp.latex(at) + ")", r"\frac{" + sp.latex(_norm(cross_at)[1]) + r"}{\left("
                    + sp.latex(_norm(first_at)[1]) + r"\right)^3}")
            d.result(r"\kappa(" + sp.latex(at) + ")", value if value.free_symbols or value.is_Rational
                     else sp.latex(value) + r" \approx " + sp.latex(sp.N(value, 4)))
    return result


def unit_normal(curve, variable, *, at=None, show=True):
    """Return the principal unit normal N, which points toward the centre of curvature.

    For a plane curve, N is the unit tangent turned 90 degrees toward the side
    the curve bends to. For a space curve, N = (a - a_T*T) / a_N. N is undefined
    where the curvature is zero, for example at inflection points.
    """
    first = velocity(curve, variable, show=False)
    second = acceleration(curve, variable, show=False)
    if show:
        d.section("Curve")
        d.chain(_p(variable), _column(curve))
        d.section("Step by step")
        d.chain(_p(variable, 1), first)
        d.chain(_p(variable, 2), second)
    if first.rows == 2:
        tangent = unit_tangent(curve, variable, show=False)
        z_cross = sp.factor(sp.trigsimp(first[0]*second[1] - first[1]*second[0]))
        turning = sp.sign(z_cross)
        result = turning*sp.Matrix([-tangent[1], tangent[0]])
        if show:
            d.chain(r"\mathbf{T}", tangent)
            d.chain(r"x'y'' - y'x''", z_cross)
            d.note("Turn $\\mathbf{T}$ by 90° toward the side the curve bends to "
                   "(sign of $x'y'' - y'x''$):")
            d.chain(r"\mathbf{N}", sp.latex(turning) + r"\begin{pmatrix} -T_2 \\ T_1 \end{pmatrix}")
            d.section("Principal unit normal")
            d.result(r"\mathbf{N}", result)
            if at is not None:
                _show_at(r"\mathbf{N}", result, variable, at)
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
        d.section("Principal unit normal")
        d.result(r"\mathbf{N}", result)
        if at is not None:
            _show_at(r"\mathbf{N}", result, variable, at)
    return result


def tangential_acceleration(velocity_vector, acceleration_vector, *, show=True):
    """Return a_T = (v . a) / |v|, the part of a that changes the speed."""
    velocity_vector = _column(velocity_vector)
    acceleration_vector = _column(acceleration_vector)
    dot = velocity_vector.dot(acceleration_vector)
    _, length = _norm(velocity_vector)
    result = sp.simplify(dot / length)
    if show:
        d.section("Velocity and acceleration")
        d.chain(r"\mathbf{v}", velocity_vector)
        d.chain(r"\mathbf{a}", acceleration_vector)
        d.section("Step by step")
        d.math(r"a_T = \frac{\mathbf{v}\cdot\mathbf{a}}{|\mathbf{v}|}")
        d.chain(r"\mathbf{v}\cdot\mathbf{a}", dot)
        d.chain(r"|\mathbf{v}|", length)
        d.section("Tangential acceleration")
        d.result("a_T", result)
    return result


def normal_acceleration(velocity_vector, acceleration_vector, *, show=True):
    """Return a_N = |v x a| / |v|, the part of a that changes the direction."""
    velocity_vector = _space_vector(velocity_vector)
    acceleration_vector = _space_vector(acceleration_vector)
    cross = velocity_vector.cross(acceleration_vector)
    _, cross_length = _norm(cross)
    _, length = _norm(velocity_vector)
    result = sp.simplify(cross_length / length)
    if show:
        d.section("Velocity and acceleration")
        d.chain(r"\mathbf{v}", velocity_vector)
        d.chain(r"\mathbf{a}", acceleration_vector)
        d.section("Step by step")
        d.math(r"a_N = \frac{|\mathbf{v}\times\mathbf{a}|}{|\mathbf{v}|}")
        d.math(_steps.cross_product_steps(velocity_vector, acceleration_vector, r"\mathbf{v}", r"\mathbf{a}"))
        d.chain(r"\mathbf{v}\times\mathbf{a}", cross)
        d.chain(r"|\mathbf{v}\times\mathbf{a}|", cross_length)
        d.chain(r"|\mathbf{v}|", length)
        d.section("Normal acceleration")
        d.result("a_N", result)
    return result


def graph_curvature(function, variable, *, at=None, interval=None, plot=False, show=True):
    """Return kappa = |f''| / (1 + f'^2)^(3/2) for the graph of y = f(x).

    ``at`` shows the curvature at that x. ``interval=(a, b)`` finds the largest
    curvature on the interval and where f'' changes sign (inflection points);
    ``plot=True`` then plots y(x) and kappa(x).
    """
    first = sp.diff(function, variable)
    second = sp.diff(function, variable, 2)
    result = sp.simplify(sp.Abs(second) / (1 + first**2)**sp.Rational(3, 2))
    if show:
        v = sp.latex(variable)
        d.section("Function")
        d.chain("f(" + v + ")", function)
        d.section("Step by step")
        d.math(r"\kappa = \frac{|f''(" + v + r")|}{\left(1 + f'(" + v + r")^2\right)^{3/2}}")
        d.show_steps(lambda: [step for step in (_steps.derivative_step(function, variable),
                                                 _steps.derivative_step(first, variable)) if step],
                     heading="Differentiate")
        d.chain("f'(" + v + ")", first)
        d.chain("f''(" + v + ")", second)
        d.chain(r"\kappa", r"\frac{\left|" + sp.latex(second) + r"\right|}{\left(1 + \left("
                + sp.latex(first) + r"\right)^2\right)^{3/2}}")
        d.section("Curvature of a graph")
        d.result(r"\kappa", result)
        if at is not None:
            _show_at(r"\kappa", result, variable, at)
        if interval is not None:
            lower, upper = interval
            grid = np.linspace(float(lower), float(upper), 2001)
            values = np.broadcast_to(sp.lambdify(variable, result, "numpy")(grid), grid.shape)
            v = sp.latex(variable)
            d.section(f"Curvature on ${sp.latex(lower)} \\le {v} \\le {sp.latex(upper)}$")
            d.math(r"\kappa_{max} \approx " + f"{values.max():.4g}" + r"\quad \text{at } " + v
                   + r" \approx " + f"{grid[values.argmax()]:.3g}")
            inflections = [root for root in sp.solve(second, variable)
                           if root.is_real and lower < root < upper]
            for root in inflections:
                slope = sp.simplify(first.subs(variable, root))
                d.math(r"f''(" + v + r") = 0 \text{ at } " + v + " = " + sp.latex(root)
                       + r",\quad f'(" + sp.latex(root) + ") = " + sp.latex(slope)
                       + r" \approx " + f"{float(slope):.3g}"
                       + rf"\ \left(\approx {np.degrees(np.arctan(float(slope))):.0f}^\circ\right)")
            if plot:
                import matplotlib.pyplot as plt
                fig, ax = plt.subplots(1, 2, figsize=(12, 4))
                ax[0].plot(grid, sp.lambdify(variable, function, "numpy")(grid))
                ax[0].set(xlabel=f"${v}$", ylabel="y", title="Graph", aspect="equal")
                ax[1].plot(grid, values)
                ax[1].set(xlabel=f"${v}$", ylabel=r"$\kappa$", title="Curvature")
                for axis in ax:
                    axis.grid(True)
                plt.show()
    return result


def sampled_curvature(velocities, accelerations, *, times=None, selected=None, plot=False, show=True):
    """Return kappa = |v x a| / |v|^3 for rows of sampled 2D or 3D vectors.

    With ``times`` the table lists the samples closest to the ``selected``
    times (speed, kappa and the radius 1/kappa), and ``plot=True`` plots kappa
    against time on a log scale.
    """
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
        d.section("Formula")
        d.math(r"\kappa_k = \frac{|\mathbf{v}_k \times \mathbf{a}_k|}{|\mathbf{v}_k|^3}")
        d.section("Curvature from samples")
        if result.ndim == 1 and times is not None:
            times = np.asarray(times, dtype=float)
            picks = selected if selected is not None else np.linspace(times[0], times[-1], 6)
            rows = []
            for sample_time in picks:
                k = int(np.argmin(np.abs(times - sample_time)))
                rows.append(f"{times[k]:.4g} & {speeds[k]:.4g} & {result[k]:.4g} & {1/result[k]:.4g}")
            d.math(r"\begin{array}{cccc} t & |\mathbf{v}| & \kappa & 1/\kappa \\ \hline "
                   + r" \\ ".join(rows) + r"\end{array}")
            if plot:
                import matplotlib.pyplot as plt
                fig, ax = plt.subplots(figsize=(12, 4))
                ax.semilogy(times, result)
                ax.set(xlabel="t", ylabel=r"$\kappa(t)$", title="Curvature (log scale)")
                ax.grid(True)
                plt.show()
        elif result.ndim == 1:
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


def acceleration_components(curve, variable, *, show=True):
    """Return ``(a_T, a_N)``: the tangential and normal parts of the acceleration.

    a_T = (v . a)/|v| changes the speed, a_N = |v x a|/|v| = kappa |v|^2
    changes the direction.
    """
    v_vector = velocity(curve, variable, show=False)
    a_vector = acceleration(curve, variable, show=False)
    dot = sp.simplify(v_vector.dot(a_vector))
    cross = _space_vector(v_vector).cross(_space_vector(a_vector))
    _, cross_length = _norm(cross)
    _, length = _norm(v_vector)
    a_T = sp.simplify(dot / length)
    a_N = sp.simplify(cross_length / length)
    if show:
        d.section("Curve")
        d.chain(_p(variable), _column(curve))
        d.section("Step by step")
        d.chain(r"\mathbf{v} = " + _p(variable, 1), v_vector)
        d.chain(r"\mathbf{a} = " + _p(variable, 2), a_vector)
        d.chain(r"|\mathbf{v}|", length)
        d.chain(r"a_T", r"\frac{\mathbf{v}\cdot\mathbf{a}}{|\mathbf{v}|}",
                r"\frac{" + sp.latex(dot) + "}{" + sp.latex(length) + "}")
        d.chain(r"a_N", r"\frac{|\mathbf{v}\times\mathbf{a}|}{|\mathbf{v}|}",
                r"\frac{" + sp.latex(cross_length) + "}{" + sp.latex(length) + "}")
        d.section("Acceleration components")
        d.result("a_T", a_T)
        d.result("a_N", a_N)
    return a_T, a_N


def arc_length(curve, variable, lower, upper, *, h=None, N=None, show=True):
    """Approximate the curve length s = integral |p'(t)| dt with Simpson's rule.

    Give the step size ``h`` or the number of subintervals ``N`` (even).
    The exact value (numerical integration) is shown for comparison.
    Returns the Simpson approximation.
    """
    from .numerical_methods import simpson_rule
    if N is None:
        if h is None:
            raise ValueError("Give h or N.")
        N = int(round((upper - lower) / h))
    first = velocity(curve, variable, show=False)
    squared, speed_expression = _norm(first)
    if show:
        v = sp.latex(variable)
        d.section("Curve")
        d.chain(_p(variable), _column(curve))
        d.section("Speed")
        d.math(r"s = \int_{" + sp.latex(lower) + "}^{" + sp.latex(upper) + r"} |" + _p(variable, 1)
               + r"|\, d" + v)
        d.chain(_p(variable, 1), first)
        d.chain("|" + _p(variable, 1) + "|", r"\sqrt{" + sp.latex(squared) + "}")
        if h is not None:
            d.math(r"h = " + sp.latex(sp.nsimplify(h)) + r"\ \Rightarrow\ N = \frac{" + sp.latex(upper)
                   + " - " + sp.latex(lower) + "}{" + sp.latex(sp.nsimplify(h)) + "} = " + str(N))
    approximation = simpson_rule(speed_expression, variable, sp.sympify(lower), sp.sympify(upper), N,
                                 show=show)
    if show:
        exact = sp.Integral(speed_expression, (variable, lower, upper)).evalf(6)
        d.section("Curve length")
        d.math(r"\boxed{s \approx " + sp.latex(sp.N(approximation, 6)) + "}")
        d.math(r"s_{\mathrm{exact}} = " + sp.latex(exact))
    return approximation


def curvature_scan(curve, variable, parameter, values, *, interval=(0, 1), highlight=(), show=True):
    """Find the parameter value that makes the largest curvature smallest.

    ``curve`` depends on ``variable`` (on ``interval``) and on ``parameter``.
    For every value in ``values`` the largest curvature along the curve is
    computed numerically. Returns ``(best_value, smallest_kappa_max)``. The
    curves for the ``highlight`` values and kappa_max against the parameter
    are plotted.
    """
    import matplotlib.pyplot as plt
    curve = _column(curve)
    first = sp.diff(curve, variable)
    second = sp.diff(curve, variable, 2)
    numerator = sp.Abs(first[0]*second[1] - first[1]*second[0])
    kappa = numerator / (first[0]**2 + first[1]**2)**sp.Rational(3, 2)
    kappa_numeric = sp.lambdify((variable, parameter), kappa, "numpy")
    curve_numeric = sp.lambdify((variable, parameter), list(curve), "numpy")
    grid = np.linspace(float(interval[0]), float(interval[1]), 2001)
    values = np.asarray(values, dtype=float)
    kappa_max = np.array([np.max(kappa_numeric(grid, value)) for value in values])
    best = values[np.argmin(kappa_max)]
    if show:
        q, p = sp.latex(variable), sp.latex(parameter)
        d.section("Method")
        d.math(r"\kappa(" + q + r") = \frac{|x'y'' - y'x''|}{\left(x'^2 + y'^2\right)^{3/2}},\qquad "
               r"\kappa_{max}(" + p + r") = \max_{" + sp.latex(interval[0]) + r"\le " + q + r"\le "
               + sp.latex(interval[1]) + r"} \kappa(" + q + "; " + p + ")")
        d.section(r"Largest curvature for each value")
        rows = [f"{value:g} & {np.max(kappa_numeric(grid, value)):.4g}" for value in highlight]
        if rows:
            d.math(r"\begin{array}{cc} " + p + r" & \kappa_{max} \\ \hline " + r" \\ ".join(rows)
                   + r"\end{array}")
        d.section("Best value")
        d.result(p, f"{best:.3g}")
        d.math(r"\kappa_{max} \approx " + f"{kappa_max.min():.4g}" + r"\quad (" + p + r" \in ["
               + f"{values[0]:g}, {values[-1]:g}" + "])")
        fig, ax = plt.subplots(1, 2, figsize=(12, 4))
        for value in highlight:
            xs, ys = curve_numeric(grid, value)
            ax[0].plot(xs, ys, label=f"${p} = {value:g}$")
        ax[0].set(xlabel="x", ylabel="y", title="Curves", aspect="equal")
        ax[0].legend()
        ax[1].plot(values, kappa_max)
        ax[1].plot(best, kappa_max.min(), "o", label=f"${p} = {best:.3g}$")
        ax[1].set(xlabel=f"${p}$", ylabel=r"$\kappa_{max}$", title="Largest curvature")
        ax[1].legend()
        for axis in ax:
            axis.grid(True)
        plt.show()
    return best, kappa_max.min()
