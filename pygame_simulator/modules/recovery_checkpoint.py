"""Versioned snapshots at safe Main Loop phase boundaries."""

import copyreg
import hashlib
import io
import json
import os
import pickle
import tempfile
from collections import deque
from pathlib import Path
from types import MappingProxyType, SimpleNamespace

DEFAULT_CHECKPOINT = Path("recovery_checkpoint.pkl")
DEFAULT_BACKTRACKING_CHECKPOINT = Path("backtracking_start_checkpoint.pkl")
DEFAULT_FILTER_CHECKPOINT = Path("marker_filter_checkpoint.pkl")
DEFAULT_J1_BEFORE_B2_CHECKPOINT = Path("j1_before_b2_checkpoint.pkl")
J1_BEFORE_B2_ENTRY = ("J1", "J1:B2")
FILTER_FORMAT = b"PDFS marker filter checkpoint v7\n"
FORMAT = b"PDFS recovery checkpoint v7\n"
BACKTRACKING_FORMAT = b"PDFS backtracking start checkpoint v7\n"


class _CheckpointUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if module == "pygame_simulator.modules.dfs_logic" and name == "BaseRecoveryGate":
            return SimpleNamespace
        return super().find_class(module, name)


def new_motion_history():
    from pygame_simulator.modules.config import MOTION_HISTORY_FRAMES

    return deque(maxlen=MOTION_HISTORY_FRAMES)


def robot_state_digest(robots):
    state = [
        (robot.robot_id, robot.role, robot.heading_deg, tuple(robot.position),
         tuple(robot.previous_position), tuple(robot.velocity), tuple(robot.acceleration),
         getattr(robot, 'recovery_marked', False),
         getattr(robot, 'recovery_marking_session_id', None))
        for robot in robots
    ]
    return hashlib.sha256(json.dumps(state, separators=(",", ":")).encode()).hexdigest()


def backtracking_checkpoint_ready(*, mode, reason, event_valid, marking_context,
                                  hold_ready_session_id, rmm_sequence, rmm_received,
                                  rmm_terminated, recovery_runtime_active):
    """Validate the shared marking entry before any RMM has been sent."""
    return (
        mode == 'RECOVERY_MARKING_START'
        and reason in ('DEAD_END', 'MARKER')
        and event_valid
        and marking_context is not None
        and hold_ready_session_id == marking_context.session_id
        and rmm_sequence == 0
        and not rmm_received
        and not rmm_terminated
        and not recovery_runtime_active
    )


def _restore_mapping_proxy(values):
    return MappingProxyType(values)


def filter_checkpoint_ready(*, mode, formation_complete, scheduler, marking_context,
                            filter_context, rmm_terminated, start_sequence, start_sent_count,
                            start_acknowledged, return_phase, recovery_runtime_active, bfs_runtime):
    return (mode == 'RECOVERY_START' and formation_complete
            and scheduler is not None and scheduler.tracker.stage == 'COMPLETE'
            and marking_context is not None and filter_context is not None
            and scheduler.context == filter_context
            and rmm_terminated and start_sequence == 0 and start_sent_count == 0
            and not start_acknowledged and return_phase == 'WAIT_RSM_ACK'
            and not recovery_runtime_active and bfs_runtime is None)


def save_checkpoint(path, state, *, backtracking=False, filter_checkpoint=False):
    if backtracking and filter_checkpoint:
        raise ValueError("Conflicting checkpoint modes")
    version = FILTER_FORMAT if filter_checkpoint else BACKTRACKING_FORMAT if backtracking else FORMAT
    if path.exists():
        raise FileExistsError(f"Checkpoint already exists: {path}. Choose a new --checkpoint-path.")
    # Live and completed sessions can both contain read-only Tree snapshots.
    stream = io.BytesIO()
    pickler = pickle.Pickler(stream, protocol=pickle.HIGHEST_PROTOCOL)
    pickler.dispatch_table = copyreg.dispatch_table.copy()
    pickler.dispatch_table[MappingProxyType] = lambda mapping: (
        _restore_mapping_proxy, (dict(mapping),))
    pickler.dump(state)
    payload = stream.getvalue()
    digest = hashlib.sha256(payload).hexdigest()
    path.parent.mkdir(parents=True, exist_ok=True)
    output = tempfile.NamedTemporaryFile(dir=path.parent, delete=False)
    temporary = Path(output.name)
    try:
        with output:
            output.write(version + digest.encode("ascii") + b"\n" + payload)
            output.flush()
            os.fsync(output.fileno())
        # Publish the complete file atomically while refusing a concurrent writer.
        try:
            os.link(temporary, path)
        except FileExistsError as error:
            raise FileExistsError(
                f"Checkpoint already exists: {path}. Choose a new --checkpoint-path."
            ) from error
    finally:
        temporary.unlink(missing_ok=True)
    return digest


def load_checkpoint(path, *, backtracking=False, filter_checkpoint=False):
    # Pickle snapshots are intended only for trusted local simulator files.
    with path.open("rb") as source:
        version = source.readline()
        expected = source.readline().strip()
        payload = source.read()
    if version != (FILTER_FORMAT if filter_checkpoint else BACKTRACKING_FORMAT if backtracking else FORMAT):
        raise ValueError(f"Unsupported Recovery checkpoint format: {path}. "
                         "Branch handoff and Global Recovery state require a v7 checkpoint.")
    digest = hashlib.sha256(payload).hexdigest()
    if digest.encode("ascii") != expected:
        raise ValueError(f"Recovery checkpoint checksum mismatch: {path}")
    state = _CheckpointUnpickler(io.BytesIO(payload)).load()
    legacy_gate = state.pop("base_recovery_gate", None)
    global_recovery = state.get("global_recovery")
    if legacy_gate is not None and global_recovery is not None:
        # The old strip was inside the corridor. Its crossing and occupancy
        # evidence cannot establish arrival beyond the actual end wall.
        ledgers = ((global_recovery.normal_return, global_recovery.marker_return)
                   if global_recovery.legacy_marker_staging else (global_recovery.target_return,))
        for ledger in (global_recovery.anchor_return, *ledgers):
            if ledger is not None:
                ledger.gate_passed_ids.clear()
                ledger.arrived_ids.clear()
                ledger.initial_base_ids.clear()
    if not 1 <= state["next_substep"] <= 8:
        raise ValueError("Invalid recovery checkpoint substep")
    # v7 already serializes the Global controller with its Tree and ledgers.
    # The deployment field distinguishes snapshots that also carry GRM state.
    dynamic_global = global_recovery is not None and "deployment_ids" in vars(global_recovery)
    if dynamic_global and not {"grm_received", "last_grm_sent_at", "grm_sequence", "relay_peers",
                               "inherited_ids", "grm_recruited_ids", "pending_branch_owners",
                               "legacy_target_ids", "pending_hold_ids", "anchor_progress",
                               "base_route_bearings", "junction_route_bearings"} <= vars(global_recovery).keys():
        raise ValueError("Incomplete Global Recovery GRM checkpoint state")
    return {**state, "digest": digest, "dynamic_global": dynamic_global}
