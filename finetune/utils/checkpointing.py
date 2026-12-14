from pathlib import Path

from .file_utils import delete_files, find_files


def get_resume_step(checkpoint: Path | None) -> int:
    if checkpoint is None:
        return 0
    if not checkpoint.is_dir():
        raise FileNotFoundError(f"Checkpoint directory not found: {checkpoint}")
    prefix, _, step = checkpoint.name.partition("-")
    if prefix != "checkpoint" or not step.isdecimal():
        raise ValueError(f"Expected a checkpoint-<step> directory, got {checkpoint}")
    return int(step)


def prune_checkpoints(saved: Path, limit: int) -> None:
    # Always keep the just-saved step, even if resuming an older run in this directory.
    others = [path for path in find_files(saved.parent) if path != saved]
    if len(others) >= limit:
        delete_files(others[: len(others) - limit + 1])
