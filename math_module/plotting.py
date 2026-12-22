"""Plots of functions and scalar fields for the notebooks."""

import matplotlib.pyplot as plt
import numpy as np
import sympy as sp

from . import _display as d


def plot_function(expression, variable, lower, upper, *, name="f", points=2001, show=True):
    """Plot f(variable) on [lower, upper], with jumps drawn as dashed lines."""
    expression = sp.sympify(expression)
    v = sp.latex(variable)
    grid = np.linspace(float(lower), float(upper), points)
    values = np.broadcast_to(np.asarray(sp.lambdify(variable, expression, "numpy")(grid), dtype=float),
                             grid.shape).copy()
    if show:
        d.section("Function")
        d.chain(name + "(" + v + ")", expression)
        d.section("Sketch")
    jumps = np.abs(np.diff(values)) > 10 * (np.nanmax(values) - np.nanmin(values) + 1e-12) / points * 50
    fig, ax = plt.subplots()
    start = 0
    for index in np.flatnonzero(jumps):
        ax.plot(grid[start:index + 1], values[start:index + 1], color="C0")
        ax.vlines(grid[index], values[index], values[index + 1], color="C0", linestyles="dashed")
        start = index + 1
    ax.plot(grid[start:], values[start:], color="C0")
    ax.set(xlabel=f"${v}$", ylabel=f"${name}({v})$", xlim=(float(lower), float(upper)))
    ax.grid(True)
    plt.show()


def plot_scalar_field(field, x_symbol, y_symbol, x_range, y_range, *, gradient=True,
                      path=None, label="f", show=True):
    """Filled contour plot of f(x, y), with gradient arrows and an optional path.

    ``path`` is an array of (x, y) points, e.g. from ``euler_method``.
    """
    field = sp.sympify(field)
    f_numeric = sp.lambdify((x_symbol, y_symbol), field, "numpy")
    xs, ys = np.meshgrid(np.linspace(*map(float, x_range), 501), np.linspace(*map(float, y_range), 201))
    if show:
        d.section("Scalar field")
        d.chain(label + "(" + sp.latex(x_symbol) + ", " + sp.latex(y_symbol) + ")", field)
        d.section("Plot")
    fig, ax = plt.subplots(figsize=(12, 3))
    surface = ax.contourf(xs, ys, np.broadcast_to(f_numeric(xs, ys), xs.shape), levels=100, cmap="coolwarm")
    fig.colorbar(surface, ax=ax, label=f"${label}$")
    if gradient:
        g_numeric = sp.lambdify((x_symbol, y_symbol), [sp.diff(field, x_symbol), sp.diff(field, y_symbol)],
                                "numpy")
        step_x = max((x_range[1] - x_range[0]) / 50, 1e-9)
        step_y = max((y_range[1] - y_range[0]) / 10, 1e-9)
        xa, ya = np.meshgrid(np.arange(x_range[0], x_range[1] + step_x / 2, step_x),
                             np.arange(y_range[0], y_range[1] + step_y / 2, step_y))
        gx, gy = g_numeric(xa, ya)
        ax.quiver(xa, ya, np.broadcast_to(gx, xa.shape), np.broadcast_to(gy, xa.shape))
    if path is not None:
        path = np.asarray(path, dtype=float)
        ax.plot(path[:, 0], path[:, 1], color="k", label="path")
        ax.plot(path[0, 0], path[0, 1], "o", color="k")
        ax.plot(path[-1, 0], path[-1, 1], "s", color="k")
        ax.legend(loc="lower right")
    ax.set(xlabel=f"${sp.latex(x_symbol)}$", ylabel=f"${sp.latex(y_symbol)}$")
    plt.tight_layout()
    plt.show()
