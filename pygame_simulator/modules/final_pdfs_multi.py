"""Run the existing Physical DFS loop on the cyclic Multi-Junction map."""

import os
import sys
from pathlib import Path


def _default_checkpoint_path(args):
    if args.save_before_j1_b2 or args.resume_before_j1_b2:
        from .recovery_checkpoint import DEFAULT_J1_BEFORE_B2_CHECKPOINT

        return DEFAULT_J1_BEFORE_B2_CHECKPOINT
    if args.save_global_checkpoint or args.resume_global:
        return Path("multi_junction_global_recovery_checkpoint.pkl")
    if args.save_filter_checkpoint or args.resume_filter:
        return Path("multi_junction_marker_filter_checkpoint.pkl")
    if args.save_backtracking_checkpoint or args.resume_backtracking:
        return Path("multi_junction_backtracking_start_checkpoint.pkl")
    return Path("multi_junction_recovery_checkpoint.pkl")


def main():
    # Match the existing entry point's SDL setup before importing the simulator.
    if "--headless" in sys.argv[1:]:
        os.environ["SDL_VIDEODRIVER"] = "dummy"
        os.environ["SDL_AUDIODRIVER"] = "dummy"

    from . import final_pdfs, multi_junction_sph_dfs_environment

    args = final_pdfs._parse_args(default_robot_count=500)
    if args.headless:
        final_pdfs.HEADLESS = True
        os.environ["SDL_VIDEODRIVER"] = "dummy"
        os.environ["SDL_AUDIODRIVER"] = "dummy"
    args.multi_junction = True
    if args.checkpoint_path is None:
        args.checkpoint_path = _default_checkpoint_path(args)

    with multi_junction_sph_dfs_environment.activate():
        final_pdfs.run_cli(args)


if __name__ == "__main__":
    main()
