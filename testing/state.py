"""Simulation fixtures. Keep reference amplitudes on the experiment side."""

from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray
from qiskit import QuantumCircuit, QuantumRegister
from qiskit.circuit.library import StatePreparation

from qsvd.upstream import Partition


@dataclass(frozen=True, eq=False)
class State:
    """A normalized bipartite pure state with a repeatable Qiskit preparation."""

    partition: Partition
    amplitudes: NDArray[np.complex128] = field(repr=False)

    def __post_init__(self):
        vec = np.array(self.amplitudes, dtype=np.complex128, copy=True)
        if vec.shape != (1 << self.partition.total,):
            raise ValueError("Expected one flat amplitude per joint basis label")
        if not np.isfinite(vec).all() or not np.isclose(
            np.vdot(vec, vec).real, 1.0, atol=1e-12, rtol=0
        ):
            raise ValueError("Amplitudes must be finite and normalized")
        vec.flags.writeable = False
        object.__setattr__(self, "amplitudes", vec)

    @property
    def matrix(self) -> NDArray[np.complex128]:
        """Coefficient matrix M[a,b] = amplitude of |a>|b>."""
        return self.amplitudes.reshape(self.partition.shape)

    def prepare(self) -> QuantumCircuit:
        """Prepare on fresh zeros. No measurement or reset in the circuit."""
        b = QuantumRegister(self.partition.n_b, "B")
        a = QuantumRegister(self.partition.n_a, "A")
        circuit = QuantumCircuit(b, a, name="upstream")
        circuit.append(StatePreparation(self.amplitudes.copy()), circuit.qubits)
        return circuit
