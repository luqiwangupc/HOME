"""The historical brute-force prototype is outside the HOME paper method.

Boundary controls are implemented deterministically by
``home.solver.run_boundary_control`` and use the same cached channel as HOME.
"""

from home.solver import run_boundary_control

__all__ = ["run_boundary_control"]
