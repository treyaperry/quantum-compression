"""Draft interfaces for the larger system. Execution is a later milestone."""

from typing import Protocol

from qiskit import ClassicalRegister, QuantumCircuit

from .codec import Codec
from .upstream import Upstream


class Controller(Protocol):
    def select(self, source: Upstream) -> Codec | None:
        """Choose an approved configuration or decline compression."""
        ...


class SecondaryTask(Protocol):
    def append(
        self,
        circuit: QuantumCircuit,
        released: tuple[int, ...],
        result: ClassicalRegister,
    ) -> None:
        """Use only released wires and record the task output in result."""
        ...


class Downstream(Protocol):
    def append(
        self,
        circuit: QuantumCircuit,
        restored: tuple[int, ...],
        result: ClassicalRegister,
    ) -> None:
        """Continue on the restored register with the secondary task's result."""
        ...
