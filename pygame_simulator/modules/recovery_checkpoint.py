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
from types import MappingProxyType

DEFAULT_CHECKPOINT = Path("recovery_checkpoint.pkl")
DEFAULT_BACKTRACKING_CHECKPOINT = Path("backtracking_start_checkpoint.pkl")
FORMAT = b"PDFS recovery checkpoint v1\n"
BACKTRACKING_FORMAT = b"PDFS backtracking start checkpoint v1\n"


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


def save_checkpoint(path, state, *, backtracking=False):
    version = BACKTRACKING_FORMAT if backtracking else FORMAT
    if backtracking:
        if path.resolve() == DEFAULT_CHECKPOINT.resolve():
            raise ValueError("Backtracking checkpoint cannot overwrite the Recovery checkpoint")
        if path.exists():
            with path.open("rb") as existing:
                if existing.readline(len(FORMAT)) == FORMAT:
                    raise ValueError("Backtracking checkpoint cannot overwrite the Recovery checkpoint")
        # A later Branch can still have inactive tree snapshots from the
        # previous Branch. Preserve their read-only maps without a global reducer.
        stream = io.BytesIO()
        pickler = pickle.Pickler(stream, protocol=pickle.HIGHEST_PROTOCOL)
        pickler.dispatch_table = copyreg.dispatch_table.copy()
        pickler.dispatch_table[MappingProxyType] = lambda mapping: (
            _restore_mapping_proxy, (dict(mapping),))
        pickler.dump(state)
        payload = stream.getvalue()
    else:
        payload = pickle.dumps(state, protocol=pickle.HIGHEST_PROTOCOL)
    digest = hashlib.sha256(payload).hexdigest()
    path.parent.mkdir(parents=True, exist_ok=True)
    output = tempfile.NamedTemporaryFile(dir=path.parent, delete=False)
    temporary = Path(output.name)
    try:
        with output:
            output.write(version + digest.encode("ascii") + b"\n" + payload)
            output.flush()
            os.fsync(output.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)
    return digest


def load_checkpoint(path, *, backtracking=False):
    # Pickle snapshots are intended only for trusted local simulator files.
    with path.open("rb") as source:
        version = source.readline()
        expected = source.readline().strip()
        payload = source.read()
    if version != (BACKTRACKING_FORMAT if backtracking else FORMAT):
        raise ValueError(f"Unsupported recovery checkpoint format: {path}")
    digest = hashlib.sha256(payload).hexdigest()
    if digest.encode("ascii") != expected:
        raise ValueError(f"Recovery checkpoint checksum mismatch: {path}")
    state = pickle.loads(payload)
    if not 1 <= state["next_substep"] <= 8:
        raise ValueError("Invalid recovery checkpoint substep")
    return {**state, "digest": digest}
