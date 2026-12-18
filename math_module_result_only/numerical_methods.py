"""Common numerical-calculus rules: symbolic quadrature and NumPy-based ODE steps."""

import numpy as np
import sympy as sp


def trapezoidal_rule(expression, variable, lower, upper, N):
    """Approximate a definite integral with the composite trapezoidal rule."""
    if N <= 0:
        raise ValueError("N must be a positive number of subintervals.")
    h_step = (upper - lower) / N
    interior = sum(
        expression.subs(variable, lower + j * h_step)
        for j in range(1, N)
    )
    return sp.simplify(h_step * (
        expression.subs(variable, lower) / 2
        + interior
        + expression.subs(variable, upper) / 2
    ))


def simpson_rule(expression, variable, lower, upper, N):
    """Approximate a definite integral with composite Simpson's 1/3 rule."""
    if N <= 0 or N % 2 != 0:
        raise ValueError("Simpson rule requires a positive even number of subintervals.")
    h_step = (upper - lower) / N
    weighted_sum = expression.subs(variable, lower) + expression.subs(variable, upper)
    weighted_sum += 4 * sum(
        expression.subs(variable, lower + j * h_step)
        for j in range(1, N, 2)
    )
    weighted_sum += 2 * sum(
        expression.subs(variable, lower + j * h_step)
        for j in range(2, N, 2)
    )
    return sp.simplify(h_step * weighted_sum / 3)


def euler_method(rate, t0, y0, h, N):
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
    states[0] = first_state
    for k in range(N):
        states[k + 1] = states[k] + h*np.asarray(rate(times[k], states[k]), dtype=float)
    return times, states


def cumulative_trapezoid(values, h):
    """Return the running trapezoidal integral of equally spaced samples.

    The result has the same length as ``values`` and starts at 0.
    """
    values = np.asarray(values, dtype=float)
    if values.ndim != 1 or values.size < 2:
        raise ValueError("Give a one-dimensional array with at least two samples.")
    return np.concatenate(([0.0], np.cumsum(h*(values[1:] + values[:-1])/2)))
