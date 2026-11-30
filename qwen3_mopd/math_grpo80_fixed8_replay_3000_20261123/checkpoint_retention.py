"""Publish a complete ordered GRPO checkpoint and keep the latest and best."""
import json
import re
import shutil
from pathlib import Path


def fsdp_checkpoint_files(checkpoint: Path, world_size: int) -> list[Path]:
    actor = checkpoint / "actor"
    config = actor / "fsdp_config.json"
    layout = json.loads(config.read_text())
    if layout.get("FSDP_version") != 1 or layout.get("world_size") != world_size:
        raise ValueError(f"Unexpected FSDP checkpoint layout: {checkpoint}")
    files = [checkpoint / "data.pt", checkpoint / "dynamic_state.json", checkpoint / "controller_rng.pt", config]
    for kind in ("model", "extra_state"):
        files.extend(actor / f"{kind}_world_size_{world_size}_rank_{rank}.pt" for rank in range(world_size))
    for path in files:
        if path.is_symlink() or not path.is_file() or path.stat().st_size == 0:
            raise ValueError(f"Incomplete checkpoint file: {path}")
    return files


def _validation_correct(validation_dir: Path, step: int, expected_rows: int) -> int:
    with (validation_dir / f"{step}.jsonl").open() as handle:
        correct = [json.loads(line)["correct"] for line in handle]
    if len(correct) != expected_rows or not correct or any(value not in (0, 1) for value in correct):
        raise ValueError(f"Invalid fixed validation result for step {step}")
    return sum(int(value) for value in correct)


def _replace_text(path: Path, content: str) -> None:
    temporary = path.with_suffix(".tmp")
    temporary.write_text(content)
    temporary.replace(path)


def publish_validated_checkpoint(
    staged: Path, step: int, validation_dir: Path, world_size: int, validation_rows: int,
) -> None:
    root = staged.parent
    final = root / f"global_step_{step}"
    fsdp_checkpoint_files(staged, world_size)
    checkpoints = {}
    for path in root.glob("global_step_*"):
        match = re.fullmatch(r"global_step_([1-9][0-9]*)", path.name)
        if not match or path.is_symlink() or not path.is_dir() or int(match[1]) >= step:
            raise ValueError(f"Unexpected existing checkpoint: {path}")
        fsdp_checkpoint_files(path, world_size)
        checkpoints[int(match[1])] = path

    scores = {saved: _validation_correct(validation_dir, saved, validation_rows) for saved in checkpoints}
    scores[step] = _validation_correct(validation_dir, step, validation_rows)
    best = max(scores, key=lambda saved: (scores[saved], saved))
    retained = {step, best}
    selection = {
        "latest_step": step,
        "latest_correct": scores[step],
        "best_step": best,
        "best_correct": scores[best],
        "validation_rows": validation_rows,
        "retained": sorted(retained),
    }

    # Publish the whole checkpoint before changing pointers or pruning old snapshots.
    staged.rename(final)
    _replace_text(root / "latest_checkpointed_iteration.txt", str(step))
    _replace_text(root / "checkpoint_selection.json", json.dumps(selection, indent=2) + "\n")
    for saved, path in checkpoints.items():
        if saved not in retained:
            shutil.rmtree(path)
    print(f"Checkpoint selection: {selection}", flush=True)
