"""Numerical-calculus rules with the intermediate values shown.

Tables are cut off after ``MAX_ROWS`` rows so a large ``N`` does not flood
the notebook output.
"""

import numpy as np
import sympy as sp

from . import _display as d

MAX_ROWS = 12


def _node_table(rows, headers):
    """Show a LaTeX array; ``rows`` holds already-LaTeXed cells."""
    shown = rows if len(rows) <= MAX_ROWS else rows[:MAX_ROWS - 1] + [[r"\vdots"] * len(headers)] + rows[-1:]
    body = r" \\ ".join(" & ".join(row) for row in shown)
    d.math(r"\begin{array}{" + "c" * len(headers) + "}" + " & ".join(headers)
           + r" \\ \hline " + body + r"\end{array}")


def _quadrature(expression, variable, lower, upper, N, weights):
    """Shared work for the trapezoidal and Simpson rules."""
    expression = sp.sympify(expression)
    h_step = (upper - lower) / N
    nodes = [lower + j * h_step for j in range(N + 1)]
    values = [expression.subs(variable, node) for node in nodes]
    weighted_sum = sum(weight * value for weight, value in zip(weights, values))
    return expression, h_step, nodes, values, weighted_sum


def _show_quadrature(name, expression, variable, lower, upper, N, h_step, nodes,
                     values, weights, formula, result):
    d.title(name)
    d.math(r"\int_{" + sp.latex(lower) + "}^{" + sp.latex(upper) + "} "
           + sp.latex(expression) + r"\, d" + sp.latex(variable) + r" \approx " + formula)
    d.math(r"h = \frac{" + sp.latex(upper) + " - " + sp.latex(lower) + "}{" + str(N)
           + "} = " + sp.latex(sp.sympify(h_step)))
    _node_table(
        [[str(j), sp.latex(sp.sympify(node)), str(weight), sp.latex(value)]
         for j, (node, weight, value) in enumerate(zip(nodes, weights, values))],
        ["j", sp.latex(variable) + "_j", r"\text{weight}", "f(" + sp.latex(variable) + "_j)"],
    )
    d.result(r"\text{approx.}", result)
    numeric = sp.sympify(result)
    if not numeric.is_Float and numeric.free_symbols == set():
        d.math(r"\approx " + sp.latex(numeric.evalf(10)))


def trapezoidal_rule_mellemregninger(expression, variable, lower, upper, N, *, show=True):
    """Approximate a definite integral with the composite trapezoidal rule."""
    if N <= 0:
        raise ValueError("N must be a positive number of subintervals.")
    weights = [1] + [2] * (N - 1) + [1]
    expression, h_step, nodes, values, weighted_sum = _quadrature(
        expression, variable, lower, upper, N, weights)
    result = sp.simplify(h_step * weighted_sum / 2)
    if show:
        _show_quadrature(
            f"Trapezoidal rule, N = {N}", expression, variable, lower, upper, N,
            h_step, nodes, values, weights,
            r"\frac{h}{2}\left(f_0 + 2f_1 + \dots + 2f_{N-1} + f_N\right)", result)
    return result


def simpson_rule_mellemregninger(expression, variable, lower, upper, N, *, show=True):
    """Approximate a definite integral with composite Simpson's 1/3 rule."""
    if N <= 0 or N % 2 != 0:
        raise ValueError("Simpson rule requires a positive even number of subintervals.")
    weights = [1] + [4 if j % 2 else 2 for j in range(1, N)] + [1]
    expression, h_step, nodes, values, weighted_sum = _quadrature(
        expression, variable, lower, upper, N, weights)
    result = sp.simplify(h_step * weighted_sum / 3)
    if show:
        _show_quadrature(
            f"Simpson's 1/3 rule, N = {N}", expression, variable, lower, upper, N,
            h_step, nodes, values, weights,
            r"\frac{h}{3}\left(f_0 + 4f_1 + 2f_2 + \dots + 4f_{N-1} + f_N\right)", result)
    return result


def _fmt(value):
    """Short text for a number or a small array."""
    array = np.atleast_1d(value)
    text = ", ".join(f"{v:.6g}" for v in array)
    if array.size == 1:
        return f"({text})" if array[0] < 0 else text
    return "(" + text + ")"


def euler_method_mellemregninger(rate, t0, y0, h, N, *, show=True):
    """Integrate y' = rate(t, y) with N explicit Euler steps of size h.

    ``rate`` is a Python function of time and state. ``y0`` may be a number or
    a NumPy array for a system of first-order ODEs. Returns the time points
    and the states, both starting with the initial condition.
    """
    if N <= 0:
        raise ValueError("N must be a positive number of steps.")
    times = t0 + h*np.arange(N + 1)
    first_state = np.asarray(y0, dtype=float)
    states = np.empty((N + 1, *first_state.shape))
    slopes = np.empty_like(states)
    states[0] = first_state
    for k in range(N):
        slopes[k] = np.asarray(rate(times[k], states[k]), dtype=float)
        states[k + 1] = states[k] + h*slopes[k]
    if show:
        d.title(f"Euler's method, h = {h}, N = {N}")
        d.math(r"y_{k+1} = y_k + h\, f(t_k, y_k)")
        _node_table(
            [[str(k), f"{times[k]:.6g}", _fmt(states[k]),
              _fmt(slopes[k]) if k < N else "",
              ((_fmt(states[k]) + " + " + f"{h:g}" + r"\cdot " + _fmt(slopes[k]) + " = "
                if first_state.size == 1 else "")  # write the sum out for scalar ODEs only
               + _fmt(states[k + 1])) if k < N else ""]
             for k in range(N + 1)],
            ["k", "t_k", "y_k", "f(t_k, y_k)", r"y_{k+1}"],
        )
        d.result(f"y({times[-1]:.6g})", _fmt(states[-1]))
    return times, states


def cumulative_trapezoid_mellemregninger(values, h, *, show=True):
    """Return the running trapezoidal integral of equally spaced samples.

    The result has the same length as ``values`` and starts at 0.
    """
    values = np.asarray(values, dtype=float)
    if values.ndim != 1 or values.size < 2:
        raise ValueError("Give a one-dimensional array with at least two samples.")
    increments = h*(values[1:] + values[:-1])/2
    result = np.concatenate(([0.0], np.cumsum(increments)))
    if show:
        d.title("Cumulative trapezoidal integral")
        d.math(r"I_0 = 0,\qquad I_{k+1} = I_k + \frac{h}{2}\left(f_k + f_{k+1}\right),"
               r"\qquad h = " + f"{h:g}")
        _node_table(
            [[str(k), f"{values[k]:.6g}",
              f"{increments[k - 1]:.6g}" if k else "", f"{result[k]:.6g}"]
             for k in range(values.size)],
            ["k", "f_k", r"\tfrac{h}{2}(f_{k-1}+f_k)", "I_k"],
        )
        d.result(f"I_{{{values.size - 1}}}", f"{result[-1]:.6g}")
    return result
