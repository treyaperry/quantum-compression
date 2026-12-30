"""Proposed Train, Encode and Decode interfaces. No optimizer is implemented."""

from typing import Protocol

from qiskit import QuantumCircuit

from .upstream import Partition, Upstream


class Codec(Protocol):
    """A trained configuration acts on the caller's existing circuit wires."""

    @property
    def partition(self) -> Partition: ...

    def encode(
        self, circuit: QuantumCircuit, wires: tuple[int, ...]
    ) -> tuple[int, ...]:
        """Append encoding. Return candidate release indices in the parent circuit."""
        ...

    def decode(self, circuit: QuantumCircuit, wires: tuple[int, ...]) -> None:
        """Append decoding after released wires have been reset to zero."""
        ...


class Trainer(Protocol):
    def train(self, source: Upstream) -> Codec:
        """Learn from repeated preparations and measurements."""
        ...
