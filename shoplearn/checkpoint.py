"""Saving and loading the learner's state as a JSON checkpoint."""

import json
import os
from pathlib import Path

FORMAT_VERSION = 1


class CheckpointError(Exception):
    """A checkpoint that is missing, damaged or of an unknown version."""


def save(path, data):
    """Write the checkpoint atomically: a crash mid-write never leaves a half file."""
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps({"format_version": FORMAT_VERSION, **data}), encoding="utf-8")
    os.replace(tmp, path)


def load(path):
    """Read a checkpoint; raise CheckpointError with a short reason if it is unusable."""
    path = Path(path)
    if not path.is_file():
        raise CheckpointError(f"checkpoint not found: {path}")
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise CheckpointError(f"checkpoint is damaged: {path}") from exc
    if not isinstance(data, dict):
        raise CheckpointError(f"checkpoint is damaged: {path}")
    version = data.get("format_version")
    if version != FORMAT_VERSION:
        raise CheckpointError(f"unsupported checkpoint format version: {version!r}")
    required = {"fee", "seed", "alpha", "half_life", "epsilon", "days_trained",
                "q", "visits", "state", "env", "agent_rng"}
    missing = required - data.keys()
    if missing:
        raise CheckpointError(f"checkpoint is damaged: missing {sorted(missing)}")
    return data