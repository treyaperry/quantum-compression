"""One entry point for experimental upstream populations."""

from numpy.typing import ArrayLike

from qsvd.upstream import Partition
from testing.state import State

from .constructed import SchmidtFamily
from .random import haar_state

POPULATIONS = ("constructed", "random", "application")


def generate(
    population: str,
    partition: Partition,
    *,
    seed: int = 0,
    weights: ArrayLike | None = None,
    phases: ArrayLike | None = None,
    basis: str | None = None,
) -> State:
    """Generate one test fixture. An application circuit source is reserved."""
    if population == "application":
        raise NotImplementedError(
            "Application-generated inputs are reserved for a later milestone"
        )
    if type(seed) is not int or seed < 0:
        raise ValueError("Seed must be a nonnegative integer")
    if population == "random":
        if weights is not None or phases is not None or basis is not None:
            raise ValueError("Only constructed inputs take weights, phases or a basis")
        return haar_state(partition, seed)
    if population != "constructed":
        raise ValueError(f"Unknown population {population!r}")
    if weights is None:
        raise ValueError("Constructed inputs require explicit Schmidt weights")
    if basis is None or basis == "rotated":
        family = SchmidtFamily.rotated(partition, seed)
    elif basis == "computational":
        family = SchmidtFamily.computational(partition)
    else:
        raise ValueError("Choose a rotated or computational basis")
    return family.member(weights, phases)
