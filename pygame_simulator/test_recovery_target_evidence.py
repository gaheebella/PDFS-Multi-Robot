"""Evidence policy tests; no branch-side detector is simulated."""
from types import SimpleNamespace
import unittest

from pygame_simulator.modules.recovery_target_evidence import (
    RecoverySide, RecoveryTargetEvidence, classify_recovery_target,
)


class RecoveryTargetEvidenceTests(unittest.TestCase):
    def setUp(self):
        self.ctx = SimpleNamespace(anchor_id=0, root_id=9, branch_id='B', session_id=4)
        self.filter_ctx = SimpleNamespace(anchor_id=0, root_marker_id=9,
                                          branch_id='B', recovery_session_id=4, filter_epoch=5)

    def robot(self, rid=1, **fields):
        data = dict(robot_id=rid, role='NORMAL', role_frozen=False,
                    recovery_marked=False, recovery_marking_session_id=None)
        data.update(fields)
        return SimpleNamespace(**data)

    def side(self, rid, side):
        return RecoveryTargetEvidence(rid, 4, 'B', 9, side)

    def decide(self, robot, side=None):
        return classify_recovery_target(robot, self.ctx, self.filter_ctx, side_evidence=side)

    def test_explicit_side_and_unknown_do_not_infer_from_rmm(self):
        item = self.robot(recovery_marked=True, recovery_marking_session_id=4)
        self.assertEqual(self.decide(item).basis, {'BRANCH_RMM'})
        self.assertEqual(self.decide(item, self.side(1, RecoverySide.JUNCTION)).basis, {'BRANCH_RMM'})
        self.assertEqual(self.decide(item, self.side(1, RecoverySide.BRANCH)).basis, {'BRANCH_RMM'})
        wrong = RecoveryTargetEvidence(1, 99, 'B', 9, RecoverySide.BRANCH)
        self.assertEqual(self.decide(item, wrong).basis, {'BRANCH_RMM'})
        self.assertFalse(self.decide(self.robot(), self.side(1, RecoverySide.BRANCH)).target)

    def test_finalized_filter_only_and_fr_keep_real_rmm(self):
        fields = dict(recovery_filter_active=True, recovery_filter_hop_valid=True,
                      recovery_filter_hop=2, recovery_filter_membership_finalized=True,
                      recovery_filter_finalized_session_id=4, recovery_filter_formation_complete=True,
                      recovery_filter_formation_session_id=4, recovery_filter_formation_attempt_id=2,
                      recovery_filter_branch_id='B', recovery_filter_session_id=4,
                      recovery_filter_root_marker_id=9, recovery_filter_epoch=5)
        item = self.robot(**fields)
        self.assertEqual(self.decide(item).basis, {'FILTER'})
        self.assertFalse(item.recovery_marked)
        item.recovery_marked, item.recovery_marking_session_id = True, 4
        self.assertEqual(self.decide(item, self.side(1, RecoverySide.BRANCH)).basis,
                         {'FILTER', 'BRANCH_RMM'})
        item.recovery_filter_epoch = 8
        self.assertEqual(self.decide(item).basis, {'BRANCH_RMM'})

    def test_excluded_roles_and_unconfirmed_membership(self):
        for item in (self.robot(rid=0), self.robot(rid=9), self.robot(role='MARKER'),
                     self.robot(role_frozen=True), self.robot(recovery_filter_active=True)):
            self.assertFalse(self.decide(item, self.side(item.robot_id, RecoverySide.BRANCH)).target)
