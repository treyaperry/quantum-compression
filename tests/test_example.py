import unittest

import numpy as np

from examples.shared_basis import mismatch
from qsvd.upstream import Partition
from testing.populations import SchmidtFamily, generate


class TestSharedBasis(unittest.TestCase):
    def test_circuit_matches_matrix_reference(self):
        p = Partition(2, 2)
        family = SchmidtFamily.rotated(p, seed=17)
        member = family.member([0.25, 0.75], [0, 1.2])
        self.assertLess(mismatch(member, family), 1e-12)
        outside = generate("random", p, seed=19)
        aligned = family.a.conj().T @ outside.matrix @ family.b.conj()
        reference = 1 - np.sum(abs(np.diag(aligned)) ** 2)
        self.assertAlmostEqual(mismatch(outside, family), reference)
