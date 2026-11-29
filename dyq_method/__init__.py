"""Production-facing DyQ-VLA controller components.

Legacy exploratory selectors remain under :mod:`analysis2`.  This package
contains the single compact controller that combines the two frozen analysis
findings without task IDs, trajectory banks, or extra policy forwards.
"""

from dyq_method.controller import (
    DirectionalPlanProfile,
    DyQController,
    DyQControllerConfig,
    load_controller_config,
)

__all__ = [
    "DirectionalPlanProfile",
    "DyQController",
    "DyQControllerConfig",
    "load_controller_config",
]
