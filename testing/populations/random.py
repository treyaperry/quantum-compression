"""Unconstrained random pure states on the complete joint Hilbert space."""

import numpy as np

from qsvd.upstream import Partition
from testing.state import State


def haar_state(partition: Partition, seed: int) -> State:
    """Normalize an isotropic complex Gaussian vector for a Haar draw."""
    rng = np.random.default_rng(seed)
    size = 1 << partition.total
    z = rng.standard_normal(size) + 1j * rng.standard_normal(size)
    return State(partition, z / np.linalg.norm(z))
