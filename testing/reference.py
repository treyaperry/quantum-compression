"""Independent classical checks for experiments only."""

import numpy as np
from numpy.typing import NDArray

from .state import State


def schmidt_weights(state: State) -> NDArray[np.float64]:
    """Squared singular values, largest first, including numerical zeros."""
    return np.linalg.svd(state.matrix, compute_uv=False) ** 2
