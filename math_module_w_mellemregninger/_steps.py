"""Detailed intermediate steps (integration rules, derivative rules, Laplace
tables, partial fractions, row reduction).

Every public ``*_steps`` function only *builds* a list of display items and
never shows anything itself. The callers run it through
``_display.limited`` so that

* a step that takes longer than ``_display.STEP_TIME_LIMIT`` seconds is
  dropped instead of making the notebook load forever, and
* nothing is shown half-way: either all the extra steps appear or none do.

The answer a function returns is always computed the same way as in
``math_module_result_only``; the steps here are only for display.
"""

import sympy as sp
from sympy.integrals.manualintegrate import integral_steps

MAX_LINES = 30          # upper bound on the number of lines one integral may produce


def L(obj):
    """LaTeX for a SymPy object (strings are passed through)."""
    return obj if isinstance(obj, str) else sp.latex(obj)


def P(obj):
    """LaTeX wrapped in parentheses when it is a sum or negative."""
    expr = sp.sympify(obj)
    text = sp.latex(expr)
    if expr.is_Add or (expr.could_extract_minus_sign() and not expr.is_Number) or (expr.is_Number and expr < 0):
        return r"\left(" + text + r"\right)"
    return text


# --------------------------------------------------------------------------- generic helpers

def _generic_parameters(expression, variable):
    """Replace parameters whose zero-ness is unknown by nonzero dummies.

    Exam answers are given for the generic case (omega != 0, s != 0, ...);
    without this SymPy splits every antiderivative into special cases.
    """
    replacements = {}
    for parameter in sp.sympify(expression).free_symbols - {variable}:
        if parameter.is_zero is None:
            assumptions = {"nonzero": True}
            if parameter.is_real:
                assumptions["real"] = True
            replacements[parameter] = sp.Dummy(parameter.name, **assumptions)
    return replacements


def _generic_branch(expression):
    """Return the general (last, 'otherwise') branch of a Piecewise, else the expression."""
    if isinstance(expression, sp.Piecewise):
        return expression.args[-1][0]
    return expression.replace(lambda e: isinstance(e, sp.Piecewise), lambda e: e.args[-1][0])


# --------------------------------------------------------------------------- integration

_U = sp.Symbol("u")


class _IntegralRenderer:
    """Turn a SymPy ``integral_steps`` rule tree into labelled LaTeX lines."""

    def __init__(self, back):
        self.back = back          # dummies -> original symbols
        self.lines = []

    def clean(self, expr):
        expr = sp.sympify(expr).subs(self.back)
        return _generic_branch(expr)

    def integral(self, integrand, variable):
        return sp.latex(sp.Integral(self.clean(integrand), self.clean(variable)))

    def add(self, label, latex):
        if len(self.lines) < MAX_LINES:
            self.lines.append((label, latex))

    def render(self, rule):
        name = type(rule).__name__
        method = getattr(self, "rule_" + name, None)
        if method is None:
            self.add(_humanise(name), self.integral(rule.integrand, rule.variable)
                     + " = " + L(self.clean(rule.eval())))
        else:
            method(rule)

    # rules -----------------------------------------------------------------
    def rule_AlternativeRule(self, rule):
        self.render(rule.alternatives[0])

    def rule_PiecewiseRule(self, rule):
        self.render(rule.subfunctions[-1][0])     # the generic case

    def _atomic(self, rule, label):
        self.add(label, self.integral(rule.integrand, rule.variable) + " = " + L(self.clean(rule.eval())))

    def rule_ConstantRule(self, rule):
        self._atomic(rule, r"Constant: $\int c\,dx = c\,x$")

    def rule_PowerRule(self, rule):
        self._atomic(rule, r"Power rule: $\int x^n\,dx = \frac{x^{n+1}}{n+1}$")

    def rule_ExpRule(self, rule):
        self._atomic(rule, r"Exponential: $\int e^{u}\,du = e^{u}$")

    def rule_SinRule(self, rule):
        self._atomic(rule, r"$\int \sin u\,du = -\cos u$")

    def rule_CosRule(self, rule):
        self._atomic(rule, r"$\int \cos u\,du = \sin u$")

    def rule_ReciprocalRule(self, rule):
        self._atomic(rule, r"$\int \frac{1}{u}\,du = \ln|u|$")

    def rule_ConstantTimesRule(self, rule):
        inner = rule.substep
        while type(inner).__name__ in ("AlternativeRule", "PiecewiseRule"):
            inner = inner.alternatives[0] if hasattr(inner, "alternatives") else inner.subfunctions[-1][0]
        line = (self.integral(rule.integrand, rule.variable) + " = " + P(self.clean(rule.constant))
                + self.integral(rule.other, rule.variable))
        if type(inner).__name__ in ("ConstantRule", "PowerRule", "ExpRule", "SinRule", "CosRule", "ReciprocalRule"):
            self.add("Move the constant outside the integral",
                     line + " = " + L(self.clean(rule.eval())))
        else:
            self.add("Move the constant outside the integral", line)
            self.render(inner)

    def rule_AddRule(self, rule):
        self.add("Linearity: integrate term by term",
                 self.integral(rule.integrand, rule.variable) + " = "
                 + " + ".join(self.integral(sub.integrand, rule.variable) for sub in rule.substeps))
        for sub in rule.substeps:
            self.render(sub)

    def rule_URule(self, rule):
        u_func = self.clean(rule.u_func)
        x = self.clean(rule.variable)
        substep_integrand = self.clean(rule.substep.integrand).subs(rule.u_var, _U)
        self.add(rf"Substitution $u = {L(u_func)}$, $du = {P(sp.diff(u_func, x))}\,d{L(x)}$",
                 self.integral(rule.integrand, rule.variable) + " = "
                 + sp.latex(sp.Integral(substep_integrand, _U)))
        inner_lines = _IntegralRenderer(self.back)
        inner_lines.render(rule.substep)
        for label, latex in inner_lines.lines:
            self.add(label, latex.replace(sp.latex(rule.u_var), "u"))
        self.add(rf"Substitute back $u = {L(u_func)}$",
                 self.integral(rule.integrand, rule.variable) + " = " + L(self.clean(rule.eval())))

    def rule_PartsRule(self, rule):
        x = self.clean(rule.variable)
        u = self.clean(rule.u)
        dv = self.clean(rule.dv)
        v = self.clean(rule.v_step.eval())
        du = sp.diff(u, x)
        self.add(r"Integration by parts: $\int u\,dv = u\,v - \int v\,du$",
                 rf"u = {L(u)},\quad dv = {L(dv)}\,d{L(x)},\quad du = {L(du)}\,d{L(x)},\quad v = {L(v)}")
        self.add("", self.integral(rule.integrand, rule.variable) + " = " + P(u) + P(v) + " - "
                 + sp.latex(sp.Integral(v*du, x)))
        if rule.second_step is not None:
            self.render(rule.second_step)
        self.add("Collect the terms", self.integral(rule.integrand, rule.variable)
                 + " = " + L(self.clean(rule.eval())))

    def rule_CyclicPartsRule(self, rule):
        self.add("Integration by parts twice gives back the original integral; solve for it",
                 self.integral(rule.integrand, rule.variable) + " = " + L(self.clean(rule.eval())))

    def rule_RewriteRule(self, rule):
        self.add("Rewrite the integrand", self.integral(rule.integrand, rule.variable) + " = "
                 + self.integral(rule.rewritten, rule.variable))
        self.render(rule.substep)


def _humanise(name):
    return name.replace("Rule", "").replace("Trig", "Trigonometric ") + " rule"


def _has_unknown(rule):
    return "DontKnowRule" in repr(rule)


def _exp_poly_terms(expression, variable):
    """Split into [(c, m, k)] with expression = sum c * variable**m * exp(k*variable), else None."""
    terms = []
    for term in sp.Add.make_args(sp.expand(expression)):
        coefficient, rest = term.as_independent(variable, as_Add=False)
        power, rate = 0, sp.S.Zero
        for factor in sp.Mul.make_args(sp.powsimp(rest, combine="exp")):
            if factor == variable:
                power += 1
            elif factor.is_Pow and factor.base == variable and factor.exp.is_Integer and factor.exp > 0:
                power += int(factor.exp)
            elif factor.func == sp.exp:
                linear = _linear_coefficient(factor.args[0], variable)
                if linear is None:
                    return None
                rate += linear[0]
                coefficient *= sp.exp(linear[1])
            else:
                return None
        terms.append((coefficient, power, sp.factor(rate)))
    return terms


def _exp_poly_lines(coefficient, power, rate, x, back):
    """Lines and antiderivative for the integral of coefficient * x**power * exp(rate*x)."""
    c = coefficient.subs(back)
    k = rate.subs(back)
    e = sp.exp(k*x)
    integral = sp.latex(sp.Integral(c*x**power*e, x))
    if k == 0:
        result = c*x**(power + 1)/(power + 1)
        return [(r"Power rule: $\int x^n\,dx = \frac{x^{n+1}}{n+1}$", integral + " = " + L(result))], result
    if power == 0:
        result = c*e/k
        return [(rf"Exponential: $\int e^{{kx}}\,dx = \frac{{e^{{kx}}}}{{k}}$, $k = {L(k)}$",
                 integral + " = " + L(result))], result
    v = e/k
    lines = [(r"Integration by parts: $\int u\,dv = u\,v - \int v\,du$",
              rf"u = {L(c*x**power)},\quad dv = {L(e)}\,d{L(x)},\quad du = {L(sp.diff(c*x**power, x))}\,d{L(x)},"
              rf"\quad v = {L(v)}"),
             ("", integral + " = " + P(c*x**power) + r"\cdot " + P(v) + " - "
              + sp.latex(sp.Integral(sp.diff(c*x**power, x)*v, x)))]
    inner_lines, inner = _exp_poly_lines(coefficient*power/rate, power - 1, rate, x, back)
    result = c*x**power*v - inner
    lines += inner_lines
    lines.append(("Collect the terms", integral + " = " + L(result)))
    return lines, result


def integration_steps(integrand, variable):
    """Return ``(lines, antiderivative)`` or ``None`` if SymPy finds no clean rule chain."""
    integrand = sp.sympify(integrand)
    replacements = _generic_parameters(integrand, variable)
    back = {dummy: original for original, dummy in replacements.items()}
    generic = integrand.subs(replacements)
    prepared = sp.powsimp(sp.expand(generic), combine="exp")
    lines = []
    if prepared != generic:
        lines.append(("Expand and combine the exponentials",
                      sp.latex(sp.Integral(integrand, variable)) + " = "
                      + sp.latex(sp.Integral(prepared.subs(back), variable))))
    rule = integral_steps(prepared, variable)
    if _has_unknown(rule):
        rewritten = sp.powsimp(sp.expand(prepared.rewrite(sp.exp)), combine="exp")
        terms = _exp_poly_terms(rewritten, variable)
        if rewritten != prepared:
            lines.append((r"Euler's formula: $\sin x = \frac{e^{ix}-e^{-ix}}{2i},\ \cos x = \frac{e^{ix}+e^{-ix}}{2}$",
                          sp.latex(sp.Integral(prepared.subs(back), variable)) + " = "
                          + sp.latex(sp.Integral(rewritten.subs(back), variable))))
        if terms is not None:
            if len(terms) > 1:
                lines.append(("Linearity: integrate term by term", " + ".join(
                    sp.latex(sp.Integral((c*variable**m*sp.exp(k*variable)).subs(back), variable))
                    for c, m, k in terms)))
            antiderivative = sp.S.Zero
            for c, m, k in terms:
                term_lines, term_result = _exp_poly_lines(c, m, k, variable, back)
                lines += term_lines
                antiderivative += term_result
            return lines[:MAX_LINES], antiderivative
        rule = integral_steps(rewritten, variable)
        if _has_unknown(rule):
            return None
    renderer = _IntegralRenderer(back)
    renderer.render(rule)
    antiderivative = _generic_branch(sp.sympify(rule.eval()).subs(back))
    return lines + renderer.lines, antiderivative


def definite_steps(antiderivative, variable, lower, upper, result, simplify):
    """Lines that insert the bounds into the antiderivative.

    For an infinite bound the boundary value follows from the known result:
    lim F = result + F(a) (or F(b) - result), so no slow limit is computed.
    """
    F = antiderivative
    v = L(variable)
    lines = [("Antiderivative", rf"F({v}) = " + L(F))]
    finite_lower = lower.is_finite is not False
    finite_upper = upper.is_finite is not False
    F_lower = F.subs(variable, lower) if finite_lower else None
    F_upper = F.subs(variable, upper) if finite_upper else None
    if finite_lower and finite_upper:
        lines.append(("Insert the bounds",
                      rf"\Big[F({v})\Big]_{{{L(lower)}}}^{{{L(upper)}}} = F({L(upper)}) - F({L(lower)}) = "
                      + P(F_upper) + " - " + P(F_lower)))
    else:
        if not finite_upper:
            F_upper = simplify(result + F_lower)
            lines.append(("The boundary term at infinity (the integral converges)",
                          rf"\lim_{{{v}\to\infty}} F({v}) = " + L(F_upper)))
        if not finite_lower:
            F_lower = simplify(F_upper - result)
            lines.append(("The boundary term at minus infinity (the integral converges)",
                          rf"\lim_{{{v}\to-\infty}} F({v}) = " + L(F_lower)))
        lines.append(("Insert the bounds", rf"F({L(upper)}) - F({L(lower)}) = " + P(F_upper) + " - " + P(F_lower)))
    return lines


def full_integral_steps(integrand, variable, lower, upper, result, simplify=sp.simplify):
    """Rule-by-rule antiderivative plus evaluation at the bounds (None if not possible)."""
    found = integration_steps(integrand, variable)
    if found is None:
        return None
    lines, antiderivative = found
    return lines + definite_steps(antiderivative, variable, sp.sympify(lower), sp.sympify(upper),
                                  result, simplify)


# --------------------------------------------------------------------------- derivatives

_OUTER = {
    sp.sin: r"\frac{d}{du}\sin u = \cos u",
    sp.cos: r"\frac{d}{du}\cos u = -\sin u",
    sp.tan: r"\frac{d}{du}\tan u = \frac{1}{\cos^2 u}",
    sp.exp: r"\frac{d}{du}e^{u} = e^{u}",
    sp.log: r"\frac{d}{du}\ln u = \frac{1}{u}",
}


def _derivative_middle(expr, x, op):
    """Return (rule label, LaTeX of the rule applied with the pieces inserted) or None."""
    if expr.is_Add:
        terms = [term for term in expr.args if term.has(x)]
        return ("Sum rule: differentiate term by term",
                " + ".join(op + r"\left[" + L(term) + r"\right]" for term in terms))
    coefficient, rest = expr.as_independent(x, as_Add=False)
    if coefficient != 1 and rest.has(x):
        inner = _derivative_middle(rest, x, op)
        if inner is None or inner[1] is None:
            label = "Constant factor" + ("; " + inner[0] if inner is not None else "")
            return (label, P(coefficient) + r"\cdot " + op + r"\left[" + L(rest) + r"\right]")
        return ("Constant factor; " + inner[0], P(coefficient) + r"\cdot\left[" + inner[1] + r"\right]")
    if expr.is_Mul:
        factors = [factor for factor in expr.args if factor.has(x)]
        u = factors[0]
        v = sp.Mul(*expr.args) / u
        return (r"Product rule: $(uv)' = u'v + uv'$",
                P(sp.diff(u, x)) + r"\cdot " + P(v) + " + " + P(u) + r"\cdot " + P(sp.diff(v, x)))
    if expr.is_Pow:
        base, exponent = expr.args
        if not exponent.has(x):
            if base == x:
                return (r"Power rule: $\frac{d}{dx}x^n = n x^{n-1}$", None)
            return (r"Chain rule: $\frac{d}{dx}g^n = n\,g^{n-1}\,g'$",
                    P(exponent) + r"\cdot " + P(base) + ("" if exponent - 1 == 1 else "^{" + L(exponent - 1) + "}")
                    + r"\cdot " + P(sp.diff(base, x)))
        if not base.has(x):
            return (r"Exponential: $\frac{d}{dx}a^{g} = a^{g}\ln(a)\,g'$", None)
    if isinstance(expr, sp.Function) and len(expr.args) == 1:
        inner = expr.args[0]
        rule = _OUTER.get(expr.func)
        if inner == x:
            return ((f"${rule}$" if rule else "Standard derivative"), None)
        u = sp.Dummy("u")
        outer = sp.diff(expr.func(u), u).subs(u, inner)
        return ("Chain rule: $f(g)' = f'(g)\\,g'$" + (f", ${rule}$" if rule else ""),
                P(outer) + r"\cdot " + P(sp.diff(inner, x)))
    return None


def derivative_step(expression, variable, partial=False):
    """One line explaining the outermost derivative rule, or None if trivial."""
    expr = sp.sympify(expression)
    x = variable
    if not expr.has(x) or expr == x:
        return None
    op = (r"\frac{\partial}{\partial " if partial else r"\frac{d}{d ") + L(x) + "}"
    result = sp.diff(expr, x)
    found = _derivative_middle(expr, x, op)
    label, middle = found if found else ("Derivative", None)
    return (label, op + r"\left[" + L(expr) + r"\right] = " + (middle + " = " if middle else "") + L(result))


def vector_derivative_steps(components, variable, names):
    """One derivative-rule line per vector component."""
    lines = []
    for name, component in zip(names, components):
        step = derivative_step(component, variable)
        if step is not None:
            lines.append((f"Component ${name}$: " + step[0], step[1]))
    return lines


# --------------------------------------------------------------------------- vectors

def cross_product_steps(a, b, name_a, name_b):
    """LaTeX that writes out a x b component by component with the values inserted."""
    a1, a2, a3 = list(a)
    b1, b2, b3 = list(b)
    formula = (r"\begin{pmatrix} a_2b_3 - a_3b_2 \\ a_3b_1 - a_1b_3 \\ a_1b_2 - a_2b_1 \end{pmatrix}")
    def times(u, v):
        return P(u) + r"\cdot " + P(v)
    inserted = (r"\begin{pmatrix}"
                + times(a2, b3) + " - " + times(a3, b2) + r" \\ "
                + times(a3, b1) + " - " + times(a1, b3) + r" \\ "
                + times(a1, b2) + " - " + times(a2, b1) + r"\end{pmatrix}")
    return name_a + r"\times " + name_b + " = " + formula + " = " + inserted


# --------------------------------------------------------------------------- Laplace tables

def _linear_coefficient(argument, variable):
    """Return (k, c) with argument = k*variable + c, or None if not linear."""
    argument = sp.expand(argument)
    k = sp.diff(argument, variable)
    if k.has(variable):
        return None
    return k, sp.simplify(argument - k*variable)


def laplace_table_steps(expression, t, s):
    """Linearity + one table rule per term. Returns list of (label, latex)."""
    lines = []
    terms = sp.Add.make_args(sp.expand(sp.sympify(expression)))
    if len(terms) > 1:
        lines.append(("Linearity: transform term by term",
                      r"\mathcal{L}\left\{" + L(expression) + r"\right\} = "
                      + " + ".join(r"\mathcal{L}\left\{" + L(term) + r"\right\}" for term in terms)))
    for term in terms:
        coefficient, rest = term.as_independent(t, as_Add=False)
        rules = []
        shift = 0
        power = 0
        unknown = False
        for factor in sp.Mul.make_args(sp.powsimp(rest, combine="exp")):
            linear = _linear_coefficient(factor.args[0], t) if factor.args else None
            if factor == t:
                power += 1
            elif factor.is_Pow and factor.base == t and factor.exp.is_Integer and factor.exp > 0:
                power += int(factor.exp)
            elif factor.func == sp.exp and linear is not None:
                shift += linear[0]
            elif factor.func in (sp.sin, sp.cos) and linear is not None and linear[1] == 0:
                b = linear[0]
                rules.append(rf"\mathcal{{L}}\{{\{factor.func.__name__}(bt)\}} = "
                             + (r"\frac{b}{s^2+b^2}" if factor.func == sp.sin else r"\frac{s}{s^2+b^2}")
                             + rf",\ b = {L(b)}")
            elif factor.func == sp.DiracDelta and linear is not None and linear[0] == 1:
                rules.append(r"\mathcal{L}\{\delta(t-c)\} = e^{-cs}" + rf",\ c = {L(-linear[1])}")
            elif factor.func == sp.Heaviside and linear is not None and linear[0] == 1:
                rules.append(r"\mathcal{L}\{\theta(t-c)\,f(t-c)\} = e^{-cs}F(s)" + rf",\ c = {L(-linear[1])}")
            else:
                unknown = True
        if power:
            if any(r"\sin" in rule or r"\cos" in rule for rule in rules):
                rules.append(r"\mathcal{L}\{t^n f(t)\} = (-1)^n \frac{d^n}{ds^n}F(s)" + rf",\ n = {power}")
            else:
                rules.append(r"\mathcal{L}\{t^n\} = \frac{n!}{s^{n+1}}" + rf",\ n = {power}")
        if not rules and not unknown:
            rules.append(r"\mathcal{L}\{1\} = \frac{1}{s}")
        if shift != 0:
            rules.append(r"\text{shift: } \mathcal{L}\{e^{at}f(t)\} = F(s-a)" + rf",\ a = {L(shift)}")
        if coefficient != 1:
            rules.insert(0, r"\text{constant factor } " + L(coefficient))
        value = sp.laplace_transform(term, t, s, noconds=True)
        label = ("Definition (integral)" if unknown else "Table: $" + r";\quad ".join(rules) + "$")
        lines.append((label, r"\mathcal{L}\left\{" + L(term) + r"\right\} = " + L(value)))
    return lines


# --------------------------------------------------------------------------- inverse Laplace

def _shift_groups(expression, s):
    """Split F(s) into {c: G(s)} with F = sum e^{-c s} G(s)."""
    groups = {}
    for term in sp.Add.make_args(expression):   # no expand: it would hide e^{-cs} in the denominator
        c = sp.S.Zero
        rest = sp.S.One
        for factor in sp.Mul.make_args(term):
            linear = _linear_coefficient(factor.args[0], s) if factor.func == sp.exp else None
            if linear is not None and linear[1] == 0 and linear[0] != 0:
                c += -linear[0]
            else:
                rest *= factor
        groups[c] = groups.get(c, sp.S.Zero) + rest
    return {c: sp.factor(G) for c, G in groups.items()}


def _rational_steps(G, s, t):
    """Factor, partial fractions (with cover-up), complete the square, table per term."""
    lines = []
    if not G.is_rational_function(s):
        return lines
    numerator, denominator = sp.fraction(sp.together(G))
    factored = sp.factor(denominator, s)
    if factored != denominator:
        lines.append(("Factor the denominator", L(denominator) + " = " + L(factored)))
    split = sp.apart(G, s)
    terms = sp.Add.make_args(split)
    if len(terms) > 1:
        lines.append(("Partial fractions", L(G) + " = " + L(split)))
        # cover-up method for simple real/complex linear poles
        for root, multiplicity in sp.roots(sp.Poly(denominator, s)).items():
            if multiplicity == 1 and root.is_real is not False and not root.has(sp.I):
                residue = sp.simplify(sp.cancel((s - root)*G).subs(s, root))
                lines.append((r"Cover-up: $A = \left[(s-p)\,F(s)\right]_{s=p}$",
                              rf"p = {L(root)}:\quad A = \left[{P(s - root)}\cdot{P(G)}\right]_{{s={L(root)}}} = {L(residue)}"))
    for term in terms:
        tn, td = sp.fraction(sp.together(term))
        poly = sp.Poly(td, s) if td.has(s) else None
        if poly is not None and poly.degree() == 2 and len(sp.roots(poly, filter=None)) and \
                not sp.factor(td, s).is_Mul and not sp.factor(td, s).is_Pow:
            d2, d1, d0 = poly.all_coeffs()
            alpha = sp.simplify(d1/(2*d2))
            beta_sq = sp.simplify(d0/d2 - alpha**2)
            beta = sp.sqrt(beta_sq)
            num_poly = sp.Poly(tn, s)
            if num_poly.degree() <= 1:
                p_coef = num_poly.coeff_monomial(s)
                q_coef = num_poly.coeff_monomial(1)
                rest = sp.simplify((q_coef - p_coef*alpha)/beta)
                prefix = "" if d2 == 1 else r"\frac{1}{" + L(d2) + "}"
                lines.append(("Complete the square",
                              L(td) + " = " + ("" if d2 == 1 else P(d2)) + r"\left[\left(s + " + L(alpha)
                              + r"\right)^2 + " + P(beta) + r"^2\right]"))
                square = r"(s+" + L(alpha) + ")^2+" + P(beta) + "^2"
                parts = []
                if p_coef != 0:
                    parts.append(("" if p_coef == 1 else P(p_coef)) + r"\frac{s+" + L(alpha) + "}{" + square + "}")
                if rest != 0:
                    parts.append(("" if rest == 1 else P(rest)) + r"\frac{" + L(beta) + "}{" + square + "}")
                lines.append((r"Split into the table forms $\frac{s+a}{(s+a)^2+b^2}\to e^{-at}\cos bt$, "
                              r"$\frac{b}{(s+a)^2+b^2}\to e^{-at}\sin bt$",
                              L(term) + " = " + prefix + r"\left[" + " + ".join(parts) + r"\right]"))
        value = sp.inverse_laplace_transform(term, s, t)
        lines.append(("Table", r"\mathcal{L}^{-1}\left\{" + L(term) + r"\right\} = " + L(value)))
    return lines


def inverse_laplace_steps(expression, s, t):
    """Time-shift theorem, then rational steps for each part."""
    lines = []
    groups = _shift_groups(sp.sympify(expression), s)
    shifted = any(c != 0 for c in groups)
    if shifted:
        lines.append((r"Time shift: $\mathcal{L}^{-1}\{e^{-cs}G(s)\} = g(t-c)\,\theta(t-c)$",
                      "F(s) = " + " + ".join(
                          (L(sp.exp(-c*s)) if c != 0 else "") + P(G) for c, G in groups.items())))
    for c, G in groups.items():
        part = _rational_steps(G, s, t)
        if shifted:
            g_t = sp.inverse_laplace_transform(G, s, t)
            lines.append(("", rf"G(s) = {L(G)}"))
            lines.extend(part)
            if c != 0:
                lines.append(("Shift by c = " + f"${L(c)}$",
                              r"g(t) = " + L(g_t) + r"\;\Rightarrow\; g(t-" + L(c) + r")\,\theta(t-" + L(c)
                              + r") = " + L(g_t.subs(t, t - c)*sp.Heaviside(t - c) if not g_t.has(sp.Heaviside)
                                            else g_t.subs(t, t - c))))
        else:
            lines.extend(part)
    return lines


# --------------------------------------------------------------------------- row reduction

def row_reduction_steps(matrix, rhs):
    """Gauss-Jordan elimination on [A | b], one display block per pivot column."""
    M = matrix.row_join(rhs)
    rows, cols = matrix.shape
    blocks = [("Augmented matrix $[A\\,|\\,\\mathbf{b}]$", _augmented(M, cols))]
    pivot_row = 0
    for col in range(cols):
        candidates = [r for r in range(pivot_row, rows) if sp.simplify(M[r, col]) != 0]
        if not candidates:
            continue
        ops = []
        r = candidates[0]
        if r != pivot_row:
            M.row_swap(r, pivot_row)
            ops.append(rf"R_{{{pivot_row + 1}}} \leftrightarrow R_{{{r + 1}}}")
        pivot = M[pivot_row, col]
        if pivot != 1:
            M[pivot_row, :] = (M[pivot_row, :]/pivot).applyfunc(sp.simplify)
            ops.append(rf"R_{{{pivot_row + 1}}} \leftarrow \frac{{R_{{{pivot_row + 1}}}}}{{{L(pivot)}}}")
        for other in range(rows):
            factor = M[other, col]
            if other != pivot_row and factor != 0:
                M[other, :] = (M[other, :] - factor*M[pivot_row, :]).applyfunc(sp.simplify)
                sign, size = ("+", -factor) if factor.could_extract_minus_sign() else ("-", factor)
                multiple = "" if size == 1 else P(size)
                ops.append(rf"R_{{{other + 1}}} \leftarrow R_{{{other + 1}}} {sign} {multiple}R_{{{pivot_row + 1}}}")
        if ops:
            blocks.append((f"Column {col + 1}: $" + r",\ ".join(ops) + "$", _augmented(M, cols)))
        pivot_row += 1
    return blocks, M[:, cols]


def _augmented(M, split):
    """LaTeX for an augmented matrix with a bar before the last column."""
    rows = []
    for r in range(M.rows):
        rows.append(" & ".join(L(M[r, c]) for c in range(M.cols)))
    return (r"\left[\begin{array}{" + "c" * split + "|" + "c" * (M.cols - split) + "}"
            + r" \\ ".join(rows) + r"\end{array}\right]")
