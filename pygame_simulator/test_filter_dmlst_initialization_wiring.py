"""Regression checks for Filter recruitment into unchanged DMLST initialization."""

from pathlib import Path
import unittest


ROOT = Path(__file__).resolve().parent / 'modules'


class FilterDMLSTInitializationWiringTests(unittest.TestCase):
    def test_filter_stability_enters_existing_initializer_with_unverified_scope(self):
        source = (ROOT / 'final_pdfs.py').read_text()
        self.assertIn('DMLSTInitializationRuntime(', source)
        self.assertIn('participant_scope_verified=False', source)
        self.assertIn('allow_unverified_scope_recovery=(', source)
        self.assertIn("anchor_motion_mode = 'DMLST_INITIALIZATION'", source)
        self.assertIn('advance_dmlst_initialization(dmlst_runtime', source)

    def test_unverified_experiment_is_explicit_and_tree_checks_remain_required(self):
        config = (ROOT / 'config.py').read_text()
        source = (ROOT / 'final_pdfs.py').read_text()
        # STEP 10 enables this explicitly for motion experiments.  Completion
        # remains separately blocked by participant_scope_verified.
        self.assertIn('ENABLE_UNVERIFIED_FILTER_RECOVERY_EXPERIMENT = True', config)
        self.assertIn("runtime.stage = 'READY_UNVERIFIED_EXPERIMENT'", source)
        self.assertIn('parent_ok and child_ok', source)
        self.assertIn('r.recovery_hop_valid is True', source)


if __name__ == '__main__':
    unittest.main()
