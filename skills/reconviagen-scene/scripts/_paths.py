"""Centralized environment-overridable path and endpoint resolver for the reconviagen-scene skill.

Configures all paths and endpoints via environment variables without editing skill scripts:
  RECONVIAGEN_REPO   : Root of the ReconViaGen (reconviagen-agent) repository (auto-detected if unset)
  RECONVIAGEN_ASSETS : Optional root directory of unpacked checkpoints/assets bundle
  SCANNET_RAW_DIR    : Root directory containing <scene_id>/dslr/... datasets
  CAMERA_CONVENTION  : 'scannetpp' (default, axis-swapped Nerfstudio) | 'nerfstudio' | 'opencv'
  BLENDER_BIN        : Path to Blender 4.x/5.x executable (auto-detected via PATH or repo)
  SAM3_PY            : Python executable for the SAM3 conda environment
  SAM3_SRC           : Path to SAM3 source checkout
  SAM3_CKPT          : Path to sam3.pt checkpoint
  SNPP_MODEL_ENV     : Conda prefix for the in-house n032000_s020000 small-object model
  ASTRA_ENDPOINT     : OpenAI-compatible /responses endpoint (default http://127.0.0.1:14000/v1)
  ASTRA_MODEL        : Vision-language code-authoring model name (default gpt-6.2-astra)
  ASTRA_AUTH_CMD     : Optional command printing bearer token; if unset, uses ROOM_REVIEW_TOKEN or OPENAI_API_KEY
"""
from __future__ import annotations

import os
import shutil
import sys
from pathlib import Path

SK = Path(__file__).resolve().parent


def get_assets_root() -> Path | None:
    env = os.environ.get("RECONVIAGEN_ASSETS")
    if env:
        return Path(env).expanduser().resolve()
    return None


def get_repo() -> Path:
    env = os.environ.get("RECONVIAGEN_REPO")
    if env:
        return Path(env).expanduser().resolve()
    for parent in SK.parents:
        if (
            (parent / "alignment" / "aha3d_lite").is_dir()
            or (parent / "skills" / "reconviagen-scene").is_dir()
            or (parent / "skills" / "scannetpp-room-reconstruction").is_dir()
            or (parent / "sam3d_objects").is_dir()
        ):
            return parent
    return SK.parents[3]


def get_runtime_search_paths() -> list[Path]:
    """Return ordered runtime helper search paths (in-repo modules first, then RECONVIAGEN_ASSETS / legacy)."""
    paths: list[Path] = []
    repo = get_repo()
    for sub in (
        "alignment/aha3d_lite",
        "alignment/marco",
        "alignment/marco/scripts",
        "inference",
    ):
        p = repo / sub
        if p.is_dir() and p not in paths:
            paths.append(p)
    if repo.is_dir() and repo not in paths:
        paths.append(repo)

    assets = get_assets_root()
    if assets and (assets / "runtime").is_dir():
        rt = assets / "runtime"
        for sub in (
            "scannetpp_office_seed_retry/tools",
            "scannetpp_office_seed_retry/scene3d",
            "aha3d_lite_tools",
            "MARCO",
            "MARCO/scripts",
            "v23_py",
            "muka_abc_eval",
            "evaltools",
            "scaling_tools",
            "repo_core",
        ):
            p = rt / sub
            if p.is_dir() and p not in paths:
                paths.append(p)

    for sub in (
        "outputs/scannetpp_office_seed_retry/tools",
        "outputs/scannetpp_office_seed_retry/scene3d",
        "outputs/aha3d_lite_batch_20261027/tools",
        "outputs/muka_abc_eval_20261022",
    ):
        p = repo / sub
        if p.is_dir() and p not in paths:
            paths.append(p)
    return paths


def get_scannet_raw() -> Path:
    env = os.environ.get("SCANNET_RAW_DIR")
    if env:
        return Path(env).expanduser().resolve()
    return (get_repo() / "data/scannetpp").resolve()


def get_blender() -> Path:
    env = os.environ.get("BLENDER_BIN")
    if env:
        return Path(env).expanduser().resolve()
    which = shutil.which("blender")
    if which:
        return Path(which)
    return get_repo() / "third_party/blender/blender"


def get_sam3_py() -> Path:
    env = os.environ.get("SAM3_PY")
    if env:
        return Path(env).expanduser()
    return Path(sys.executable)


def get_sam3_src() -> Path:
    env = os.environ.get("SAM3_SRC")
    if env:
        return Path(env).expanduser()
    return get_repo() / "third_party/sam3"


def get_sam3_ckpt() -> Path:
    env = os.environ.get("SAM3_CKPT")
    if env:
        return Path(env).expanduser()
    assets = get_assets_root()
    if assets:
        return assets / "public/sam3/sam3.pt"
    return get_repo() / "checkpoints/sam3/sam3.pt"


def get_model_env() -> Path:
    env = os.environ.get("SNPP_MODEL_ENV")
    if env:
        return Path(env).expanduser()
    return Path(sys.executable).resolve().parents[1]


def get_astra_config() -> dict:
    endpoint = os.environ.get("ASTRA_ENDPOINT", "http://127.0.0.1:14000/v1")
    model = os.environ.get("ASTRA_MODEL", "gpt-6.2-astra")
    auth_cmd_env = os.environ.get("ASTRA_AUTH_CMD")
    cfg = {
        "model": model,
        "endpoint": endpoint,
        "max_input_token_usd": os.environ.get("ASTRA_MAX_INPUT_TOKEN_USD", "8e-06"),
        "max_output_token_usd": os.environ.get("ASTRA_MAX_OUTPUT_TOKEN_USD", "4e-05"),
    }
    if auth_cmd_env:
        cfg["auth_command"] = auth_cmd_env.split()
    return cfg
