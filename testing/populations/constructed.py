"""Controlled states with shared pairs of Schmidt basis vectors."""

from dataclasses import dataclass, field

import numpy as np
from numpy.typing import ArrayLike, NDArray

from qsvd.upstream import Partition
from testing.state import State


def _basis(rows: int, columns: int, rng: np.random.Generator):
    # A thin QR avoids a 32768 x 32768 unitary for a 15+1 partition.
    size = (rows, columns)
    z = rng.standard_normal(size) + 1j * rng.standard_normal(size)
    q, r = np.linalg.qr(z, mode="reduced")
    diagonal = np.diag(r)
    return q * (diagonal / np.abs(diagonal))


@dataclass(frozen=True, eq=False)
class SchmidtFamily:
    """Columns of A and B are orthonormal local kets in paired label order."""

    partition: Partition
    a: NDArray[np.complex128] = field(repr=False)
    b: NDArray[np.complex128] = field(repr=False)

    def __post_init__(self):
        length = min(self.partition.shape)
        for name, rows in zip(("a", "b"), self.partition.shape):
            basis = np.array(getattr(self, name), dtype=np.complex128, copy=True)
            if basis.shape != (rows, length) or not np.allclose(
                basis.conj().T @ basis, np.eye(length), atol=1e-12, rtol=0
            ):
                raise ValueError(
                    f"Expected {length} orthonormal columns in basis {name}"
                )
            basis.flags.writeable = False
            object.__setattr__(self, name, basis)

    @classmethod
    def computational(cls, partition: Partition) -> "SchmidtFamily":
        da, db = partition.shape
        k = min(da, db)
        return cls(partition, np.eye(da, k), np.eye(db, k))

    @classmethod
    def rotated(cls, partition: Partition, seed: int) -> "SchmidtFamily":
        """Draw a reproducible pair of complex local bases, independent of weights."""
        da, db = partition.shape
        k = min(da, db)
        rng = np.random.default_rng(seed)
        return cls(partition, _basis(da, k, rng), _basis(db, k, rng))

    def member(self, weights: ArrayLike, phases: ArrayLike | None = None) -> State:
        """Use squared Schmidt coefficients and optional phases in radians."""
        if np.iscomplexobj(weights) or np.iscomplexobj(phases):
            raise ValueError("Weights and phases must be real")
        w = np.asarray(weights, dtype=float)
        if w.ndim != 1 or not 1 <= w.size <= min(self.partition.shape):
            raise ValueError("Provide 1 to min(dim A, dim B) Schmidt weights")
        if (
            not np.isfinite(w).all()
            or (w < 0).any()
            or not np.isclose(w.sum(), 1.0, atol=1e-12, rtol=0)
        ):
            raise ValueError("Weights must be finite, nonnegative and sum to one")
        angles = np.zeros_like(w) if phases is None else np.asarray(phases, dtype=float)
        if angles.shape != w.shape or not np.isfinite(angles).all():
            raise ValueError("Provide one finite phase per weight")
        coeff = np.sqrt(w / w.sum()) * np.exp(1j * angles)
        # B contains ket columns, so their outer products use transpose, not adjoint.
        matrix = (self.a[:, : w.size] * coeff) @ self.b[:, : w.size].T
        return State(self.partition, matrix.ravel())
