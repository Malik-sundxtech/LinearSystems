# Linear Systems Exam 

A reusable notebook for Fourier series/transforms, Laplace transforms and RC/LCR circuits, numerical calculus, vector calculus in 2D and 3D, curve geometry, and Gauss/Stokes theorems. Each section has an example question and editable inputs.

**How to use:** run cells from top to bottom. For a new exercise, replace the example function, interval, coefficients, or vector field in the marked input cells, then rerun that section. Keep exact values such as `sp.Rational(1, 3)` when possible; use `sp.N(...)` when you need a decimal. If SymPy is missing from the notebook kernel, install it in a separate cell with `%pip install sympy`, then restart the kernel.

## Common Python and SymPy notation

The imports cell below loads `x`, `t`, `s`, and the other shared symbols. Use `sp.` for SymPy commands because the notebook starts with `import sympy as sp`.

### Writing expressions and functions

| Math notation / task | Python with SymPy |
|---|---|
| Add, subtract, multiply, divide | `x + y`, `x - y`, `x*y`, `x/y` |
| Powers | `x**2`, `x**n` (`**` means power) |
| $\pi$, Euler's number $e$, imaginary unit $i$ | `sp.pi`, `sp.E`, `sp.I` |
| Infinity | `sp.oo` (negative infinity: `-sp.oo`) |
| Exact fraction $1/3$ | `sp.Rational(1, 3)` |
| Decimal approximation | `sp.N(expression, 8)` (8 significant digits) |
| Sine, cosine, tangent | `sp.sin(x)`, `sp.cos(x)`, `sp.tan(x)` |
| Hyperbolic sine and cosine | `sp.sinh(x)`, `sp.cosh(x)` |
| Exponential $e^x$ | `sp.exp(x)` (or `sp.E**x`) |
| Natural log, base-10 log | `sp.log(x)`, `sp.log(x, 10)` |
| Square root, absolute value | `sp.sqrt(x)`, `sp.Abs(x)` |
| Complex modulus (magnitude) | `modulus(z)` |
| Principal complex argument in radians | `argument(z)` |
| Sign, factorial | `sp.sign(x)`, `sp.factorial(n)` |
| Unit step, Dirac delta | `sp.Heaviside(t)`, `sp.DiracDelta(t)` |
| Piecewise definition | `sp.Piecewise((x**2, x < 0), (x, True))` |

Heaviside is a switch that turns on at its step location. DiracDelta represents an ideal impulse: its point value is not an ordinary finite height, but its total area is 1. A Piecewise expression chooses a formula according to its conditions.

### Symbols, assumptions, equations, and algebra

| Task | Python with SymPy |
|---|---|
| Declare real symbols | `x, t = sp.symbols('x t', real=True)` |
| Declare positive parameters | `R, C = sp.symbols('R C', positive=True)` |
| Declare an integer index | `n = sp.symbols('n', integer=True, positive=True)` |
| Declare an unknown function | `f = sp.Function('f')(t)` |
| Build an equation $x^2=4$ | `eq = sp.Eq(x**2, 4)` |
| Solve for $x$ | `sp.solve(eq, x)` |
| Substitute one or more values | `expr.subs(x, 2)`, `expr.subs({x: 2, t: 1})` |
| Simplify, expand, factor | `sp.simplify(expr)`, `sp.expand(expr)`, `sp.factor(expr)` |
| Collect powers of a variable | `sp.collect(expr, x)` |
| Evaluate numerically | `sp.N(expr.subs(x, 2), 8)` |

Assumptions such as real, positive, and integer tell SymPy what values are allowed; they are not results. Declaring a decay parameter positive lets SymPy treat the associated exponential as decaying. If an exercise allows a negative parameter, use a symbol without the positive assumption.

Use `sp.Eq(left, right)` to write an equation. A single `=` in Python assigns a value to a name; it does not mean “equals.” Also, `^` is bitwise XOR in Python, so write `x**2` for $x^2$.

### Interpreting signs and values

A sign has meaning from the quantity it belongs to. A negative coordinate or scalar may simply lie below the chosen zero reference. A negative vector component points opposite to that coordinate axis. A negative derivative means the function decreases as its input increases. A negative Fourier coefficient flips that sine or cosine contribution, changing phase; it does not mean negative frequency or negative signal energy. Negative divergence indicates net inward flow (a sink), while positive divergence indicates net outward flow (a source). A negative definite integral is signed area below the axis, not an error by itself.

### Calculus and series

| Math task | Python with SymPy |
|---|---|
| First or second derivative | `sp.diff(f, x)`, `sp.diff(f, x, 2)` |
| Partial derivative | `sp.diff(f, x)` (repeat with other variables as needed) |
| Indefinite or definite integral | `sp.integrate(f, x)`, `sp.integrate(f, (x, a, b))` |
| Multiple integral | `sp.integrate(f, (x, a, b), (y, c, d))` |
| Limit | `sp.limit(f, x, 0)` |
| Infinite sum | `sp.summation(term, (n, 1, sp.oo))` |
| Taylor series around $x=0$ | `sp.series(f, x, 0, 6)` |

A derivative measures local change: a positive value means the function rises as its input increases, and a negative value means it falls. A partial derivative changes one coordinate while holding the others fixed. A definite integral is signed accumulation, so portions below the axis subtract from portions above it. SymPy omits the arbitrary constant from an indefinite integral; add + C when writing the full family of antiderivatives.

For exact fractions, write `sp.Rational(1, 3)` instead of `1/3`; otherwise Python creates an ordinary decimal before SymPy sees the expression.

### Fourier and Laplace transforms

This notebook uses angular frequency for the Fourier transform, so the safest way to match its convention is to enter the defining integrals directly:

```python
F_omega = sp.integrate(f_t * sp.exp(-sp.I*omega*t), (t, -sp.oo, sp.oo))
f_back = sp.integrate(F_omega * sp.exp(sp.I*omega*t), (omega, -sp.oo, sp.oo)) / (2*sp.pi)
```

The minus sign in the forward kernel selects this Fourier convention; the inverse kernel has the opposite sign and the factor 1/(2π). For a real signal, positive and negative frequencies form conjugate pairs. The magnitude of F describes how strong a frequency component is, while its angle describes phase. A negative real lobe means a phase reversal, not negative energy; squared magnitude is nonnegative. At ω = 0, F(0) is the signed area under f(t). Your Fourier-transform slides also show that delaying a signal adds a phase shift that changes linearly with frequency.

For Laplace transforms, SymPy has built-in commands:

```python
F_s = sp.laplace_transform(f_t, t, s, noconds=True)
f_back = sp.inverse_laplace_transform(F_s, s, t)
```

The Laplace variable s is generally complex, s = σ + iω. Its real part σ controls the exponential weighting: positive σ damps later-time values in the integral, while negative σ amplifies them. Whether the transform converges depends on the function and its region of convergence.

### Vectors, curves, and Gauss/Stokes calculations

Create a vector or matrix with `sp.Matrix`. For vectors `u` and `v`, use `u.dot(v)` for a dot product and `u.cross(v)` for a 3D cross product. For a vector field `F = sp.Matrix([P, Q, R])`, common 3D operators can be written as:

```python
variables = (x, y, z)
grad_phi = sp.Matrix([sp.diff(phi, q) for q in variables])
div_F = sum(sp.diff(F[j], variables[j]) for j in range(3))
curl_F = sp.Matrix([
    sp.diff(F[2], y) - sp.diff(F[1], z),
    sp.diff(F[0], z) - sp.diff(F[2], x),
    sp.diff(F[1], x) - sp.diff(F[0], y),
])
```

For a parameterized curve r(t), the position vector gives the point on the path. Its derivative r′(t) is the tangent and points in the direction the path is followed as t increases; a negative component means motion opposite that coordinate axis. The speed is |r′(t)|, which is never negative, and the arc length is the integral of that speed. Curvature κ = |dT/ds| is nonnegative: larger κ means a tighter turn, with local radius approximately 1/κ. Torsion measures how the curve twists out of its osculating plane; its sign depends on orientation, and zero torsion describes a planar curve. These meanings follow the ParametricCurves slides.

For a matrix system $A\mathbf{x}=\mathbf{b}$, $A$ contains the coefficients, $\mathbf{x}$ the unknown values, and $\mathbf{b}$ the known right-hand side. LUsolve finds $\mathbf{x}$ while keeping exact fractions when possible. A negative component of $\mathbf{x}$ is not automatically wrong; it means that unknown is opposite to the chosen positive sign convention.

For Gauss’ theorem, the surface integral of $\mathbf{F}\cdot\mathbf{n}$ is the signed flux through a closed surface, with $\mathbf{n}$ normally chosen outward. Positive total flux means net flow out of the volume; negative total flux means net flow in. Gauss’ theorem says that this equals the volume integral of $\nabla\cdot\mathbf{F}$, the sum of local sources and sinks. Zero total flux means outward and inward flow balance; it does not mean the field is zero everywhere.

For Stokes’ theorem, the line integral around a closed curve is circulation: it adds the component of $\mathbf{F}$ that points along the direction of travel. Its value equals the surface integral of $\nabla\times\mathbf{F}\cdot\mathbf{n}$. The curve direction and surface normal must match the right-hand rule; reversing the orientation reverses the sign. On a parameterized surface $\mathbf{r}(u,v)$, $\mathbf{r}_u\times\mathbf{r}_v$ sets that normal direction. Your GaussAndStokes and SummaryVectorCalculus slides emphasize these orientation and source/sink interpretations.

For numerical evaluation of a symbolic expression at many points, `sp.lambdify(x, expr, 'numpy')` converts it into a function that works with NumPy arrays.

The Fourier transform convention used here is angular frequency:

$$F(\omega)=\int_{-\infty}^{\infty} f(t)e^{-i\omega t}\,dt, \qquad
f(t)=\frac{1}{2\pi}\int_{-\infty}^{\infty}F(\omega)e^{i\omega t}\,d\omega.$$

The one-sided Laplace transform is

$$F(s)=\mathcal{L}\{f(t)\}=\int_0^\infty f(t)e^{-st}\,dt.$$

The argument uses the principal branch, measured in radians; it is undefined for zero. `modulus` and `argument` are imported from `math_modules` below.