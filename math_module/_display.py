"""Small display helpers that show the intermediate steps.

Only cheap operations happen here: ``sp.latex`` on objects that are already
computed or on unevaluated ``sp.Integral``/``sp.Derivative`` objects. Nothing
in this file triggers a new integration or a ``simplify`` call, so showing the
steps never makes a function slower than its result-only counterpart.
"""

import sympy as sp
from IPython.display import Markdown, Math, display


def tex(obj):
    """Return LaTeX for a SymPy object; strings are treated as raw LaTeX."""
    return obj if isinstance(obj, str) else sp.latex(obj)


def section(text):
    """Show a section heading with a rule above it (one per part of the answer)."""
    display(Markdown(f"---\n### {text}"))


def title(text):
    """Show a bold sub-heading inside a section."""
    display(Markdown(f"**{text}**"))


def note(text):
    """Show a short explanatory sentence (Markdown, may contain $...$)."""
    display(Markdown(text))


def chain(*parts):
    """Show ``parts[0] = parts[1] = ...`` on one line."""
    display(Math(" = ".join(tex(part) for part in parts)))


def math(latex):
    """Show raw LaTeX."""
    display(Math(latex))


def result(lhs, value):
    """Show the final result in a box."""
    display(Math(r"\boxed{" + tex(lhs) + " = " + tex(value) + "}"))


# --------------------------------------------------------------------------- detailed steps

import signal
import threading
import time

#: Seconds one block of detailed steps may take before it is skipped.
STEP_TIME_LIMIT = 5.0


class _StepTimeout(Exception):
    pass


def limited(function, *args, seconds=None, **kwargs):
    """Run ``function`` with a time limit; return its value, or None on timeout/error.

    Uses SIGALRM where available (Linux/macOS, the main thread, as in Jupyter)
    so a slow SymPy call is really interrupted. Elsewhere the work runs in a
    background thread and is abandoned after the limit.
    """
    seconds = STEP_TIME_LIMIT if seconds is None else seconds
    if hasattr(signal, "SIGALRM") and threading.current_thread() is threading.main_thread():
        def on_alarm(*_):
            raise _StepTimeout
        previous_handler = signal.signal(signal.SIGALRM, on_alarm)
        previous_remaining = signal.getitimer(signal.ITIMER_REAL)[0]
        started = time.monotonic()
        signal.setitimer(signal.ITIMER_REAL, seconds if not previous_remaining
                         else min(seconds, previous_remaining))
        try:
            return function(*args, **kwargs)
        except Exception:
            return None
        finally:
            signal.setitimer(signal.ITIMER_REAL, 0)
            signal.signal(signal.SIGALRM, previous_handler)
            if previous_remaining:
                remaining = previous_remaining - (time.monotonic() - started)
                signal.setitimer(signal.ITIMER_REAL, max(remaining, 1e-3))
    box = {}

    def target():
        try:
            box["value"] = function(*args, **kwargs)
        except Exception:
            pass

    worker = threading.Thread(target=target, daemon=True)
    worker.start()
    worker.join(seconds)
    return box.get("value")


def steps(lines, heading=None):
    """Show ``(label, latex)`` lines: the label as text, the LaTeX as a formula."""
    if not lines:
        return False
    if heading:
        note(f"*{heading}*")
    for label, latex in lines:
        if label:
            note(label)
        math(latex)
    return True


def show_steps(builder, *args, heading=None, **kwargs):
    """Build steps under the time limit and show them; return True if shown."""
    lines = limited(builder, *args, **kwargs)
    return steps(lines, heading) if lines else False
