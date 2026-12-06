"""Machine resource paths with portable in-repo and environment-variable resolution."""
from __future__ import annotations

import json
import os
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
MARCO_ROOT_DEFAULT = BASE.parent.resolve()


def _resolve_env_or_default(name: str) -> Path | None:
    assets = os.environ.get("RECONVIAGEN_ASSETS")
    if name == "marco_root":
        env = os.environ.get("MARCO_ROOT")
        return Path(env).expanduser().resolve() if env else MARCO_ROOT_DEFAULT
    if name == "marco_checkpoint":
        env = os.environ.get("MARCO_CKPT") or os.environ.get("MARCO_CHECKPOINT")
        if env:
            return Path(env).expanduser().resolve()
        if assets:
            cand = Path(assets).expanduser().resolve() / "checkpoints/marco_release.pth"
            if cand.is_file():
                return cand
        return (MARCO_ROOT_DEFAULT / "checkpoints/marco_release.pth").resolve()
    if name == "torch_hub":
        env = os.environ.get("TORCH_HUB")
        if env:
            return Path(env).expanduser().resolve()
        torch_home = os.environ.get("TORCH_HOME")
        if torch_home:
            return (Path(torch_home).expanduser().resolve() / "hub").resolve()
        return (Path.home() / ".cache/torch/hub").resolve()
    return None


def resource(name: str) -> Path:
    resolved = _resolve_env_or_default(name)
    if resolved is not None:
        return resolved
    config = json.loads((BASE / "configs/resources.json").read_text())
    value = config["paths"][name]
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = (MARCO_ROOT_DEFAULT / path).resolve()
    return path
