"""Modulus and principal argument of complex expressions, with steps shown."""

import sympy as sp

from . import _display as d


def modulus_mellemregninger(expression, *, show=True):
    """Return a readable modulus, preserving real expressions inside bars.

    With ``show=True`` the real and imaginary parts and |z| = sqrt(Re^2 + Im^2)
    are displayed.
    """
    value = sp.sympify(expression)
    if value.is_nonnegative is True:
        result = value
        reason = r"z \ge 0, \text{ so } |z| = z"
    elif value.is_real is True:
        result = sp.Abs(value)
        reason = r"z \text{ is real, so } |z| \text{ is kept with bars}"
    else:
        result = sp.simplify(sp.Abs(value))
        reason = None

    if show:
        d.title("Modulus")
        d.chain("z", value)
        if reason:
            d.math(reason)
        else:
            re_part, im_part = value.as_real_imag()
            d.chain(r"\operatorname{Re}(z)", re_part)
            d.chain(r"\operatorname{Im}(z)", im_part)
            d.math(r"|z| = \sqrt{\operatorname{Re}(z)^2 + \operatorname{Im}(z)^2} = \sqrt{"
                   + sp.latex(re_part**2 + im_part**2, order="none") + "}")
        d.result("|z|", result)
    return result


def _exponential_phase(value):
    """Extract the phase from a positive amplitude times one complex exponential."""
    exponential_form = sp.simplify(value.rewrite(sp.exp))
    exponential_factors = exponential_form.atoms(sp.exp)
    if len(exponential_factors) != 1:
        return None, None

    exponential = next(iter(exponential_factors))
    exponent = exponential.args[0]
    amplitude = sp.simplify(
        (exponential_form / exponential) * sp.exp(sp.re(exponent))
    )
    if amplitude.is_positive is True:
        return sp.simplify(sp.im(exponent)), exponential_form
    return None, None


def argument_mellemregninger(expression, *, return_in_arg=True, show=True):
    """Return an argument in radians.

    By default, return SymPy's principal argument. For a real-valued
    expression, return 0 when it is positive, pi when it is negative, and nan
    when it is zero. With ``return_in_arg=False``, return a simple unwrapped
    phase for expressions SymPy can rewrite as a positive amplitude times one
    complex exponential. That phase is a representative modulo ``2*pi``.
    """
    value = sp.sympify(expression)
    if show:
        d.title("Argument")
        d.chain("z", value)

    if value.is_zero is True:
        if show:
            d.math(r"z = 0 \Rightarrow \arg(z) \text{ is undefined}")
        return sp.nan

    if value.is_real is True:
        result = sp.Piecewise(
            (sp.S.Zero, value > 0),
            (sp.pi, value < 0),
            (sp.nan, True),
        )
        if show:
            d.math(r"z \text{ is real: } \arg(z) = 0 \text{ for } z>0,\ "
                   r"\pi \text{ for } z<0")
            d.result(r"\arg(z)", result)
        return result

    if not return_in_arg:
        phase, exponential_form = _exponential_phase(value)
        if phase is not None:
            if show:
                d.note("Rewrite as a positive amplitude times one exponential "
                       "$A\\,e^{i\\theta}$ and read off $\\theta$:")
                d.chain("z", exponential_form)
                d.result(r"\theta", phase)
            return phase

    re_part, im_part = value.as_real_imag()
    result = sp.simplify(sp.arg(value))
    if show:
        d.chain(r"\operatorname{Re}(z)", re_part)
        d.chain(r"\operatorname{Im}(z)", im_part)
        d.math(r"\arg(z) = \operatorname{atan2}\big(\operatorname{Im}(z),\,"
               r"\operatorname{Re}(z)\big) \in (-\pi, \pi]")
        d.result(r"\arg(z)", result)
    return result
