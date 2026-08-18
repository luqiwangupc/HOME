"""Deprecated compatibility module.

HOME does not invoke CVXPY for the CPU block. Use
``home.solver.closed_form_cpu_update``.
"""

from home.solver import closed_form_cpu_update

__all__ = ["closed_form_cpu_update"]
