# QSVD Lab

Generate repeatable bipartite inputs for a variational quantum compression experiment.
The first experiment asks whether two states with different Schmidt spectra can use
the same pair of local basis transformations.

**Version 0.1** implements constructed and random pure states, Qiskit preparations
and classical reference checks. The compression and scheduling modules define
interfaces only. Application circuits are reserved for a later experiment.

## First run

Use Python 3.11 or newer from the extracted repository root. Python 3.12 was used
for the reference run. Create a virtual environment with `python -m venv .venv`.
Activate it with `.\.venv\Scripts\Activate.ps1` in Windows PowerShell or
`source .venv/bin/activate` in Bash.

```shell
python -m pip install -e .
python -m unittest -v
python -m examples.shared_basis
```

To reproduce the tested dependency versions on Python 3.12, use
`python -m pip install -r requirements-tested.txt -e .` for the install step.
No account, cloud simulator or hardware access is required.

### Read the first experiment

The example prepares four inputs and applies the **same** known local transformations
to all four. It computes the exact probability of unequal labels from the Qiskit
statevector. This is the coincidence cost from Section 3.1.3 of the manuscript.
The reference run gave the following results.

| Input | Schmidt weights, rounded | Mismatch |
| --- | --- | ---: |
| Family member 1 | 0.70, 0.20, 0.08, 0.02 | 0.000000 |
| Family member 2 | 0.50, 0.50, 0, 0 | 0.000000 |
| Different local bases | 0.70, 0.20, 0.08, 0.02 | 0.872863 |
| Haar draw | 0.5271, 0.2633, 0.1915, 0.0181 | 0.687070 |

Compare rows 1 and 2 to isolate a change in spectrum and phase. Compare rows 1
and 3 to isolate a change in bases. The known transformations provide a positive
control for a future optimizer. These values do not measure trained performance
or reconstruction fidelity. Seeded QR results can vary across numerical libraries.

## Generate one state

```shell
python -m testing.generate constructed --a 2 --b 2 --seed 17 --weights 0.7 0.2 0.08 0.02
python -m testing.generate constructed --a 1 --b 1 --basis computational --weights 0.5 0.5 --phases 0 1.5707963267948966
python -m testing.generate random --a 3 --b 2 --seed 42 --out results/random42.npz
```

- **Registers** use 1 or more qubits each and 2 to 16 qubits in total. Asymmetric
  partitions work for generation. The paired-label example uses equal sizes.
- **Constructed** takes nonnegative weights that sum to one. These are squared
  Schmidt coefficients. Each weight belongs to a paired basis label in input order.
  Omitted trailing labels have zero weight. The number of positive weights sets
  the rank. Phases are in radians and default to zero.
- **Basis** defaults to rotated. Reuse a seed and partition to reproduce the same
  paired local bases across spectra. The computational basis ignores the seed.
- **Random** draws a Haar-distributed pure state by normalizing a vector of
  independent complex Gaussian entries. The seed selects the state. This models
  arbitrary pure inputs, without assumptions about an efficient preparation circuit.
- **Application** raises an explicit error until a real upstream workload is available.

The default seed is 0. The CLI prints at most eight sorted reference weights.
It counts singular values above 1e-12 for the numerical rank. Use a fresh output
path for each run. Existing files are protected against accidental overwrite.

## Work in Python

```python
from qsvd.upstream import Partition
from testing.populations import SchmidtFamily, generate
from testing.reference import schmidt_weights

p = Partition(2, 2)
family = SchmidtFamily.rotated(p, seed=17)
first = family.member([0.7, 0.2, 0.08, 0.02])
second = family.member([0.5, 0.5], phases=[0, 1.0])
random_input = generate("random", p, seed=42)

circuit = first.prepare()  # Fresh QuantumCircuit on each call
print(first.matrix)  # Experiment-side coefficient matrix
print(schmidt_weights(second))  # Independent classical SVD
```

To load the saved random input without repeating the sampling step, run this
from the directory where you generated the file.

```python
import json
import numpy as np
from qsvd.upstream import Partition
from testing.state import State

with np.load("results/random42.npz", allow_pickle=False) as saved:
    meta = json.loads(saved["metadata"].item())
    p = Partition(meta["n_a"], meta["n_b"])
    restored = State(p, saved["amplitudes"])
    print(meta, saved["schmidt_weights"])
```

## Repository map

| Path | Responsibility |
| --- | --- |
| `qsvd/upstream.py` | Register dimensions, wire indices and the repeatable preparation contract |
| `qsvd/codec.py` | Proposed Train, Encode and Decode interfaces |
| `qsvd/system.py` | Proposed controller, secondary workload and downstream interfaces |
| `testing/populations/` | Population dispatch, shared Schmidt families and random pure states |
| `testing/state.py` | Amplitude validation and conversion to a fresh Qiskit circuit |
| `testing/reference.py` | Independent reference spectra for validation |
| `testing/generate.py` | Command-line entry point and optional experiment capture |
| `examples/shared_basis.py` | Controlled comparison using one fixed pair of transformations |
| `tests/` | Regression tests including the analytical example from Section 3.2 |

## Mathematical and system conventions

For paired local ket columns A and B and coefficients cᵢ = √wᵢ exp(iφᵢ),
the coefficient matrix is **M = A diag(c) Bᵀ**. The transpose is intentional.
Each column of B is already a ket. When both bases are square, undoing these
local bases gives A† M B* = diag(c). The code uses thin bases for unequal
dimensions to avoid unnecessary square matrices.

The logical order is |A⟩|B⟩. Entry M[a,b] is flat index a × 2ⁿᴮ + b.
Qiskit wire 0 is the least significant bit, so the circuit allocates B first.
Use the partition's `a_qubits` and `b_qubits` to select wires.
See IBM's [bit ordering guide](https://quantum.cloud.ibm.com/docs/en/qiskit/bit-ordering).

The operational package has no dependency on the testing package. The future
trainer should consume repeated preparations and measurement outcomes only.
The simulator can inspect the [StatePreparation](https://quantum.cloud.ibm.com/docs/en/api/qiskit/qiskit.circuit.library.StatePreparation)
gate's amplitude parameters, so this separation is a research convention, not
a security boundary. Exclude those parameters and the reference spectra from
model features. Evaluate realistic preparation costs separately with application
circuits. The 16-qubit checks cover generation and circuit construction, without
synthesizing a full 16-qubit gate sequence.

For the future system experiment, compare the same downstream task with and
without compression. Encode on the parent circuit, run a secondary task on the
released wire IDs, record its result, reset those wires, decode, and consume the
result downstream. Track peak qubits, latency and both task outputs. Applying
the inverse immediately would miss the effect of disposing of the released state.
