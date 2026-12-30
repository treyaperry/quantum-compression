"""Check whether one known pair of local basis transforms works for two states."""

import numpy as np
from qiskit.quantum_info import Statevector

from qsvd.upstream import Partition, Upstream
from testing.populations import SchmidtFamily, generate
from testing.reference import schmidt_weights


def mismatch(source: Upstream, family: SchmidtFamily) -> float:
    """Apply a known reference basis to a fresh circuit and sum off-diagonal mass."""
    p = source.partition
    if p != family.partition or p.n_a != p.n_b:
        raise ValueError("The coincidence example requires matching, equal partitions")
    circuit = source.prepare()
    circuit.unitary(family.a.conj().T, list(p.a_qubits), label="U_A")
    circuit.unitary(family.b.conj().T, list(p.b_qubits), label="U_B")
    probabilities = (
        Statevector.from_instruction(circuit).probabilities().reshape(p.shape)
    )
    return float(probabilities[~np.eye(p.shape[0], dtype=bool)].sum())


def main():
    partition = Partition(2, 2)
    family = SchmidtFamily.rotated(partition, seed=17)
    weights = [0.70, 0.20, 0.08, 0.02]
    samples = {
        "member 1": family.member(weights),
        "member 2": family.member([0.5, 0.5], phases=[0, np.pi / 3]),
        "other basis": generate("constructed", partition, seed=18, weights=weights),
        "Haar draw": generate("random", partition, seed=19),
    }

    # Oracle for testing only. A future optimizer must learn its own transforms.
    for label, state in samples.items():
        cost = mismatch(state, family)
        print(
            f"{label:12}  mismatch={cost:.6f}  weights={schmidt_weights(state).round(4)}"
        )


if __name__ == "__main__":
    main()
