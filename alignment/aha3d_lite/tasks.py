"""Lightweight shared helpers for alignment/aha3d_lite modules."""
from __future__ import annotations

import json
import os
from pathlib import Path

REPO = Path(os.environ.get("RECONVIAGEN_REPO", Path(__file__).resolve().parents[2])).resolve()
OUT = Path(os.environ.get("AHA3D_OUT_DIR", REPO / "outputs/aha3d_alignment")).resolve()
BASE = Path(os.environ.get("AHA3D_BASE_DIR", OUT)).resolve()
V = Path(os.environ.get("AHA3D_VAL_DIR", OUT)).resolve()
SCENES: list[str] = []
ids: list[list[int]] = []
labels: list[list[str]] = []
seeds = [17, 83, 137]
jobs: list[tuple] = []


def rd(path: str | Path):
    return json.loads(Path(path).read_text())


def src(scene: str) -> Path:
    return BASE / scene
