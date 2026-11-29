"""Rename this file to solution.py and replace the body with your implementation.

The official scorer imports ssd_template_match from solution.py. The function
must match the baseline's contract and return values within the stated
tolerances of the baseline on the public and hidden test suites.
"""

from __future__ import annotations

import numpy as np

# You may import only the Python standard library and numpy.
# The official scoring environment does not install scipy, numba, or cython.


def ssd_template_match(images: np.ndarray, templates: np.ndarray) -> np.ndarray:
    """Return SSD between every template and every placement in every image.

    See starter/baseline.py for the full contract.
    """
    raise NotImplementedError("replace this with your implementation")
