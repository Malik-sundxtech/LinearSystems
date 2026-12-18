from IPython.display import Math, Markdown, display
import sympy as sp


def display_text(string):
    """Show Markdown text (headings, sentences with $...$ maths, tables)."""
    return display(Markdown(string))


def display_math(string):
    """Show a raw LaTeX string."""
    return display(Math(string))


def display_symbol(name, value):
    """Show ``name = value``, e.g. display_symbol(r"\\vec{v}(t)", v_t).

    ``evaluate=False`` keeps SymPy from turning the equation into True/False,
    which also makes matrices work as values.
    """
    return display(sp.Eq(sp.Symbol(name), value, evaluate=False))


def display_function(name, variables, value):
    """Show ``name(variables) = value``, e.g. display_function("F", omega, F_omega).

    ``variables`` is one symbol or a tuple of symbols: display_function("f", (x, y), f_xy).
    """
    if not isinstance(variables, (tuple, list)):
        variables = (variables,)
    return display(sp.Eq(sp.Function(name)(*variables), value, evaluate=False))


def display_equation(lhs, rhs=None):
    """Show ``lhs = rhs`` for any two SymPy objects, or a single expression/equation."""
    if rhs is None:
        return display(lhs)
    return display(sp.Eq(lhs, rhs, evaluate=False))
