"""Regression tests for non-fatal Initial Recruitment hop diagnostics."""

import math
import os
import unittest

os.environ.setdefault('SPH_DFS_LIBRARY_MODE', '1')

from pygame_simulator.modules.final_pdfs import diagnostic_finite_hop_bucket


class RecruitmentHopDiagnosticTests(unittest.TestCase):
    def test_finite_initial_recruitment_hops_are_bucketed(self):
        self.assertEqual(diagnostic_finite_hop_bucket(1, 4), (1, 'FINITE'))
        self.assertEqual(diagnostic_finite_hop_bucket(2.0, 4), (2, 'FINITE'))
        self.assertEqual(diagnostic_finite_hop_bucket(3, 4), (3, 'FINITE'))
        self.assertEqual(diagnostic_finite_hop_bucket(4.0, 4), (4, 'FINITE'))

    def test_unknown_hops_never_coerce_to_int(self):
        self.assertEqual(diagnostic_finite_hop_bucket(float('inf'), 4),
                         (None, 'INFINITE'))
        self.assertEqual(diagnostic_finite_hop_bucket(float('nan'), 4),
                         (None, 'NAN'))
        self.assertEqual(diagnostic_finite_hop_bucket(None, 4),
                         (None, 'NONE_OR_NON_NUMERIC'))


if __name__ == '__main__':
    unittest.main()
