import unittest

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
from qiskit.quantum_info import Statevector, partial_trace

from qsvd.upstream import Partition
from testing.populations import SchmidtFamily, generate
from testing.reference import schmidt_weights
from testing.state import State


class TestInputs(unittest.TestCase):
    def test_paper_example(self):
        # Section 3.2 and the appendix. Undo the analytical Ry rotations.
        def ry(theta):
            c, s = np.cos(theta / 2), np.sin(theta / 2)
            return np.array([[c, -s], [s, c]])

        offset = np.arctan(np.sqrt(3) / 2)
        family = SchmidtFamily(
            Partition(1, 1), ry(np.pi / 2 - offset), ry(np.pi / 2 + offset)
        )
        w = (1 + np.sqrt(0.84)) / 2
        state = family.member([w, 1 - w])
        expected = np.sqrt([0.2, 0.6, 0.0, 0.2])
        assert_allclose(state.amplitudes, expected, atol=1e-14)
        self.assertTrue(Statevector.from_instruction(state.prepare()).equiv(expected))
        assert_allclose(schmidt_weights(state), [w, 1 - w])

    def test_shared_basis_with_changing_spectrum_rank_and_phase(self):
        p = Partition(2, 2)
        family = SchmidtFamily.rotated(p, seed=41)
        for weights in ([1], [0.5, 0.5], [0.1, 0.4, 0, 0.5]):
            phases = np.arange(len(weights)) * 0.7
            state = generate("constructed", p, seed=41, weights=weights, phases=phases)
            diagonal = np.zeros(4, dtype=complex)
            diagonal[: len(weights)] = np.sqrt(weights) * np.exp(1j * phases)
            aligned = family.a.conj().T @ state.matrix @ family.b.conj()
            assert_allclose(aligned, np.diag(diagonal), atol=1e-13)
            assert_allclose(
                schmidt_weights(state),
                sorted(abs(diagonal) ** 2, reverse=True),
                atol=1e-13,
            )

    def test_computational_labels_and_phases(self):
        state = generate(
            "constructed",
            Partition(1, 2),
            weights=[0.5, 0.5],
            phases=[0, np.pi / 2],
            basis="computational",
        )
        expected = np.zeros(8, complex)
        expected[[0, 5]] = np.array([1, 1j]) / np.sqrt(2)
        assert_allclose(state.amplitudes, expected, atol=1e-14)

    def test_different_bases_equal_spectra(self):
        p = Partition(2, 2)
        x, y = [generate("constructed", p, seed=i, weights=[0.8, 0.2]) for i in (1, 2)]
        self.assertFalse(np.allclose(x.amplitudes, y.amplitudes))
        assert_allclose(schmidt_weights(x), schmidt_weights(y), atol=1e-13)

    def test_haar_reproducible_complex(self):
        p = Partition(3, 2)
        x = generate("random", p, seed=7)
        assert_array_equal(x.amplitudes, generate("random", p, seed=7).amplitudes)
        self.assertFalse(
            np.allclose(x.amplitudes, generate("random", p, seed=8).amplitudes)
        )
        self.assertGreater(np.linalg.norm(x.amplitudes.imag), 0)
        self.assertAlmostEqual(np.linalg.norm(x.amplitudes), 1)

    def test_qiskit_register_order_and_repeatability(self):
        for p in (Partition(1, 2), Partition(2, 1), Partition(2, 2)):
            for kind, options in (
                ("random", {}),
                ("constructed", {"weights": [0.8, 0.2]}),
            ):
                with self.subTest(partition=p, kind=kind):
                    state = generate(kind, p, seed=31, **options)
                    circuit = state.prepare()
                    self.assertEqual(circuit.num_qubits, p.total)
                    circuit.x(0)
                    fresh = state.prepare()
                    self.assertEqual([reg.name for reg in fresh.qregs], ["B", "A"])
                    vector = Statevector.from_instruction(fresh)
                    self.assertTrue(vector.equiv(state.amplitudes))
                    rho_a = partial_trace(vector, list(p.b_qubits))
                    rho_b = partial_trace(vector, list(p.a_qubits))
                    m = state.matrix
                    assert_allclose(rho_a.data, m @ m.conj().T, atol=1e-12)
                    assert_allclose(rho_b.data, m.T @ m.conj(), atol=1e-12)

    def test_sixteen_qubit_limit(self):
        for p in (Partition(8, 8), Partition(15, 1), Partition(1, 15)):
            x = generate("constructed", p, seed=42, weights=[0.75, 0.25])
            self.assertEqual(x.amplitudes.size, 65536)
            self.assertEqual(x.prepare().num_qubits, 16)
            assert_allclose(schmidt_weights(x)[:2], [0.75, 0.25])
        self.assertEqual(generate("random", Partition(8, 8)).amplitudes.size, 65536)

    def test_invalid_partitions(self):
        for a, b in [(0, 1), (-1, 2), (2.5, 1), (True, 1), (1, 0), (9, 8)]:
            with self.assertRaises(ValueError):
                Partition(a, b)

    def test_invalid_constructed_arguments(self):
        for weights in (
            [],
            [1, 0, 0],
            [0, 0],
            [1.1, -0.1],
            [0.3, 0.4],
            [np.nan],
            [1j],
            [[1]],
        ):
            with self.assertRaises(ValueError):
                generate("constructed", Partition(1, 1), weights=weights)
        for phases in ([0, 0], [np.inf], [1j]):
            with self.assertRaises(ValueError):
                generate("constructed", Partition(1, 1), weights=[1], phases=phases)
        with self.assertRaises(ValueError):
            SchmidtFamily(Partition(1, 1), np.ones((2, 2)), np.eye(2))

    def test_invalid_states(self):
        for vector in ([1, 0], [1, 1, 0, 0], [0, 0, np.inf, 0]):
            with self.assertRaises(ValueError):
                State(Partition(1, 1), vector)

    def test_no_population_fallback(self):
        p = Partition(1, 1)
        with self.assertRaises(NotImplementedError):
            generate("application", p)
        with self.assertRaises(ValueError):
            generate("random", p, weights=[1])
        with self.assertRaises(ValueError):
            generate("random", p, seed=-1)
        with self.assertRaises(ValueError):
            generate("unknown", p)
