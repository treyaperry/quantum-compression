"""Contract for an upstream circuit that can be prepared repeatedly."""

from dataclasses import dataclass
from typing import Protocol

from qiskit import QuantumCircuit

MAX_QUBITS = 16


@dataclass(frozen=True)
class Partition:
    """Logical ket order |A>|B>. B occupies the low-order qubits."""

    n_a: int
    n_b: int

    def __post_init__(self):
        if any(type(n) is not int or n < 1 for n in (self.n_a, self.n_b)):
            raise ValueError("Each register needs a positive integer qubit count")
        if self.total > MAX_QUBITS:
            raise ValueError(f"At most {MAX_QUBITS} total input qubits are supported")

    @property
    def total(self) -> int:
        return self.n_a + self.n_b

    @property
    def shape(self) -> tuple[int, int]:
        return (1 << self.n_a, 1 << self.n_b)

    @property
    def a_qubits(self) -> tuple[int, ...]:
        return tuple(range(self.n_b, self.total))

    @property
    def b_qubits(self) -> tuple[int, ...]:
        return tuple(range(self.n_b))


class Upstream(Protocol):
    """Consumers can request a fresh preparation without a reference solution."""

    @property
    def partition(self) -> Partition: ...

    def prepare(self) -> QuantumCircuit:
        """Return a fresh, measurement-free circuit acting on all-zero qubits."""
        ...
