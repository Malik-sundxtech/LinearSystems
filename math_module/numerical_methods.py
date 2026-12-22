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
    d.section("Integral")
    d.math(r"\int_{" + sp.latex(lower) + "}^{" + sp.latex(upper) + "} "
           + sp.latex(expression) + r"\, d" + sp.latex(variable) + r" \approx " + formula)
    d.section("Nodes and weights")
    d.math(r"h = \frac{" + sp.latex(upper) + " - " + sp.latex(lower) + "}{" + str(N)
           + "} = " + sp.latex(sp.sympify(h_step)))
    _node_table(
        [[str(j), sp.latex(sp.sympify(node)), str(weight), sp.latex(value)]
         for j, (node, weight, value) in enumerate(zip(nodes, weights, values))],
        ["j", sp.latex(variable) + "_j", r"\text{weight}", "f(" + sp.latex(variable) + "_j)"],
    )
    d.section(name)
    d.result(r"\text{approx.}", result)
    numeric = sp.sympify(result)
    if not numeric.is_Float and numeric.free_symbols == set():
        d.math(r"\approx " + sp.latex(numeric.evalf(10)))


def trapezoidal_rule(expression, variable, lower, upper, N, *, show=True):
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


def simpson_rule(expression, variable, lower, upper, N, *, show=True):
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


def _shown_indices(count):
    """Row indices a table shows: all of them, or the first rows and the last."""
    if count <= MAX_ROWS:
        return list(range(count))
    return list(range(MAX_ROWS - 2)) + [None, count - 1]


def _table(row, count, headers):
    """Show a table, building only the rows that are displayed."""
    rows = [[r"\vdots"] * len(headers) if k is None else row(k) for k in _shown_indices(count)]
    body = r" \\ ".join(" & ".join(r) for r in rows)
    d.math(r"\begin{array}{" + "c" * len(headers) + "}" + " & ".join(headers)
           + r" \\ \hline " + body + r"\end{array}")


def _as_rate(rate, variables):
    """Turn a SymPy right-hand side into a NumPy function rate(t, y)."""
    if callable(rate) and not isinstance(rate, sp.Basic):
        return rate, None
    time_symbol, state_symbols = variables
    expression = sp.sympify(rate)
    scalar = not isinstance(state_symbols, (list, tuple))
    symbols = [state_symbols] if scalar else list(state_symbols)
    function = sp.lambdify((time_symbol, *symbols),
                           expression if scalar else list(sp.Matrix(expression)), "numpy")
    if scalar:
        return (lambda tt, yy: function(tt, float(np.atleast_1d(yy)[0]))), expression
    return (lambda tt, yy: np.array(function(tt, *yy), dtype=float)), expression


def euler_method(rate, t0, y0, h, N, *, variables=None, compare_exact=False,
                 return_rates=False, show=True):
    """Integrate y' = rate(t, y) with N explicit Euler steps of size h.

    ``rate`` is either a Python function ``rate(t, y)`` or a SymPy expression.
    For an expression give ``variables=(t, y)``, where ``y`` is the state
    symbol, or a tuple of symbols for a system (then ``rate`` is a list or
    Matrix with one entry per state). ``y0`` is a number or a list for a system.

    ``compare_exact=True`` (scalar SymPy ODEs) also solves the ODE exactly and
    shows the error at the last step. Returns ``(times, states)``, plus the
    rates ``f(t_k, y_k)`` at every point with ``return_rates=True``.
    """
    if N <= 0:
        raise ValueError("N must be a positive number of steps.")
    function, expression = _as_rate(rate, variables) if variables else (rate, None)
    times = t0 + h*np.arange(N + 1)
    first_state = np.asarray(y0, dtype=float)
    states = np.empty((N + 1, *first_state.shape))
    slopes = np.empty_like(states)
    states[0] = first_state
    for k in range(N):
        slopes[k] = np.asarray(function(times[k], states[k]), dtype=float)
        states[k + 1] = states[k] + h*slopes[k]
    slopes[N] = np.asarray(function(times[N], states[N]), dtype=float)
    if show:
        d.section("Method")
        if expression is not None:
            time_symbol, state_symbols = variables
            if isinstance(state_symbols, (list, tuple)):
                d.math(r"\frac{d}{d" + sp.latex(time_symbol) + r"}" + sp.latex(sp.Matrix(state_symbols))
                       + " = " + sp.latex(sp.Matrix(expression)))
            else:
                d.math(sp.latex(state_symbols) + "' = " + sp.latex(expression))
        d.math(r"y_{k+1} = y_k + h\, f(t_k, y_k),\qquad t_0 = " + f"{t0:g}"
               + r",\quad y_0 = " + _fmt(first_state) + r",\quad h = " + f"{h:g}"
               + r",\quad N = " + str(N))
        d.section("Steps")
        scalar = first_state.size == 1
        _table(lambda k: [str(k), f"{times[k]:.6g}", _fmt(states[k]),
                          _fmt(slopes[k]) if k < N else "",
                          ((_fmt(states[k]) + " + " + f"{h:g}" + r"\cdot " + _fmt(slopes[k]) + " = "
                            if scalar else "") + _fmt(states[k + 1])) if k < N else ""],
               N + 1, ["k", "t_k", "y_k", "f(t_k, y_k)", r"y_{k+1}"])
        d.section("Euler's method")
        d.result(f"y({times[-1]:.6g})", _fmt(states[-1]))
        if compare_exact and expression is not None:
            time_symbol, state_symbol = variables
            y_function = sp.Function("y")
            ode = sp.Eq(y_function(time_symbol).diff(time_symbol),
                        expression.subs(state_symbol, y_function(time_symbol)))
            exact = sp.dsolve(ode, ics={y_function(t0): y0}).rhs
            exact_end = float(exact.subs(time_symbol, times[-1]))
            d.section("Exact solution for comparison")
            d.math(r"y(" + sp.latex(time_symbol) + ") = " + sp.latex(sp.simplify(exact)))
            d.math(f"y({times[-1]:.6g}) = {exact_end:.6g},\\qquad "
                   f"\\text{{error}} = {float(states[-1].ravel()[0]) - exact_end:.4g}")
    if return_rates:
        return times, states, slopes
    return times, states


def cumulative_trapezoid(values, h, *, plot=False, show=True):
    """Return the running trapezoidal integral of equally spaced samples.

    The result has the same length as ``values`` and starts at 0. With
    ``plot=True`` the samples and the running integral are plotted.
    """
    values = np.asarray(values, dtype=float)
    if values.ndim != 1 or values.size < 2:
        raise ValueError("Give a one-dimensional array with at least two samples.")
    increments = h*(values[1:] + values[:-1])/2
    result = np.concatenate(([0.0], np.cumsum(increments)))
    if show:
        d.section("Method")
        d.math(r"I_0 = 0,\qquad I_{k+1} = I_k + \frac{h}{2}\left(f_k + f_{k+1}\right),"
               r"\qquad h = " + f"{h:g}")
        d.section("Steps")
        _table(lambda k: [str(k), f"{values[k]:.6g}",
                          f"{increments[k - 1]:.6g}" if k else "", f"{result[k]:.6g}"],
               values.size, ["k", "f_k", r"\tfrac{h}{2}(f_{k-1}+f_k)", "I_k"])
        d.section("Cumulative trapezoidal integral")
        d.result(f"I_{{{values.size - 1}}}", f"{result[-1]:.6g}")
        if plot:
            import matplotlib.pyplot as plt
            grid = h*np.arange(values.size)
            fig, ax = plt.subplots(1, 2, figsize=(12, 4))
            ax[0].plot(grid, values)
            ax[0].set(xlabel="t", ylabel="f(t)", title="Samples")
            ax[1].plot(grid, result)
            ax[1].set(xlabel="t", ylabel="I(t)", title="Running integral")
            for axis in ax:
                axis.grid(True)
            plt.show()
    return result
