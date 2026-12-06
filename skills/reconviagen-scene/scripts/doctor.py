"""Preflight environment & dataset compatibility doctor for scannetpp-room-reconstruction.

Run before starting a reconstruction on a new machine or new dataset:
  python scripts/doctor.py [--scene-dir /path/to/raw/<sid>] [--obs-dir /path/to/obs/<sid>]
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

SK = Path(__file__).resolve().parent
if str(SK) not in sys.path:
    sys.path.insert(0, str(SK))
from _paths import (
    get_assets_root,
    get_astra_config,
    get_blender,
    get_model_env,
    get_repo,
    get_sam3_ckpt,
    get_sam3_py,
    get_sam3_src,
    get_scannet_raw,
)
from camera_io import _to_opencv_c2w


def check_mark(ok: bool) -> str:
    return "[OK]  " if ok else "[WARN]"


def main():
    ap = argparse.ArgumentParser(description="Preflight environment & dataset checker for scannetpp-room-reconstruction.")
    ap.add_argument("--scene-dir", type=Path, default=None, help="Optional <raw>/<scene_id> directory to validate camera convention & uprightness")
    ap.add_argument("--obs-dir", type=Path, default=None, help="Optional obs directory to validate projection metric depth")
    args = ap.parse_args()

    print("=== 1. Core Paths & Environment ===")
    repo = get_repo()
    blender = get_blender()
    sam3_py = get_sam3_py()
    sam3_src = get_sam3_src()
    sam3_ckpt = get_sam3_ckpt()
    model_env = get_model_env()
    scannet_raw = get_scannet_raw()
    astra = get_astra_config()

    checks = [
        ("RECONVIAGEN_REPO", repo.is_dir(), str(repo)),
        ("BLENDER_BIN", blender.is_file(), str(blender)),
        ("SAM3_PY", sam3_py.is_file(), str(sam3_py)),
        ("SAM3_SRC", sam3_src.is_dir(), str(sam3_src)),
        ("SAM3_CKPT", sam3_ckpt.is_file(), str(sam3_ckpt)),
        ("SNPP_MODEL_ENV", (model_env / "bin/python").is_file(), str(model_env)),
        ("SCANNET_RAW_DIR", scannet_raw.is_dir(), str(scannet_raw)),
    ]
    for label, ok, val in checks:
        print(f"  {check_mark(ok)} {label:18s}: {val}")

    print("\n=== 2. Python Packages & CUDA ===")
    for pkg in ("numpy", "PIL", "scipy", "trimesh", "plyfile", "cv2", "open3d", "torch"):
        try:
            mod = __import__(pkg)
            extra = ""
            if pkg == "torch":
                extra = f" (cuda={mod.cuda.is_available()}, devices={mod.cuda.device_count()})"
            print(f"  [OK]   {pkg:18s}{extra}")
        except Exception as exc:
            print(f"  [WARN] {pkg:18s}: {exc}")

    print("\n=== 3. Astra / OpenAI-Compatible API Config ===")
    has_token = bool(os.environ.get("ROOM_REVIEW_TOKEN") or os.environ.get("OPENAI_API_KEY"))
    has_cmd = bool(astra.get("auth_command") and Path(astra["auth_command"][0]).is_file())
    print(f"  [INFO] endpoint          : {astra['endpoint']}")
    print(f"  [INFO] model             : {astra['model']}")
    print(f"  {check_mark(has_token or has_cmd)} auth              : env_token={has_token}, auth_cmd={astra.get('auth_command')}")

    print("\n=== 4. In-House Checkpoint & Registration Runtime ===")
    assets = get_assets_root()
    in_repo_fill = repo / "inference/decode.py"
    in_repo_marco = repo / "alignment/aha3d_lite/align_locked.py"
    if assets and (assets / "runtime").is_dir():
        plan = assets / "runtime/eval_plans/n032000_s020000/plan.json"
        fill_tools = in_repo_fill if in_repo_fill.is_file() else assets / "runtime/fill_ten_tools/decode.py"
        marco_dir = in_repo_marco if in_repo_marco.is_file() else assets / "runtime/scannetpp_office_seed_retry/tools/align_locked.py"
        marco_ckpt = assets / "checkpoints/marco_release.pth"
    else:
        plan = repo / "outputs/lasa1m_scaling_h232882_40k_20261124/evaluation/n032000_s020000/plan.json"
        fill_tools = in_repo_fill if in_repo_fill.is_file() else repo / "outputs/scannetpp_office_seed_retry/fill_ten/17/tools/decode.py"
        marco_dir = in_repo_marco if in_repo_marco.is_file() else repo / "outputs/scannetpp_office_seed_retry/tools/align_locked.py"
        marco_ckpt = Path(os.environ.get("MARCO_CKPT", repo / "alignment/marco/checkpoints/marco_release.pth"))
    for label, p in [
        ("n032000_s020000 plan", plan),
        ("fill_ten tools", fill_tools),
        ("AHA3D+MARCO runtime", marco_dir),
        ("MARCO release ckpt", marco_ckpt),
    ]:
        print(f"  {check_mark(p.is_file())} {label:22s}: {p}")

    if args.scene_dir:
        print(f"\n=== 5. Dataset Compatibility Audit: {args.scene_dir} ===")
        cal_p = args.scene_dir / "dslr/nerfstudio/transforms_undistorted.json"
        if not cal_p.is_file():
            print(f"  [WARN] Missing {cal_p}")
        else:
            cal = json.loads(cal_p.read_text())
            frames = [f for f in cal.get("frames", []) if not f.get("is_bad")]
            test_f = [f for f in cal.get("test_frames", []) if not f.get("is_bad")]
            print(f"  [OK]   Resolution: {cal.get('w')}x{cal.get('h')} | train={len(frames)} | test={len(test_f)}")
            if len(frames) < 25:
                print("  [WARN] <25 training frames: small objects may lack independent witness views (consider dense frame extraction).")
            conv = os.environ.get("CAMERA_CONVENTION", "scannetpp")
            ups = []
            zs = []
            for item in frames[:50]:
                C = _to_opencv_c2w(item["transform_matrix"], conv)
                # OpenCV +Y is down, so upright camera in +Z up world has -C[2,1] > 0.7
                ups.append(float(-C[2, 1]))
                zs.append(float(C[2, 3]))
            med_up = float(np.median(ups)) if ups else 0.0
            med_z = float(np.median(zs)) if zs else 0.0
            ok_up = med_up > 0.65
            print(f"  {check_mark(ok_up)} Camera uprightness (convention={conv}): median cam_up_z={med_up:.3f}, median cam_z={med_z:.2f}m")
            if not ok_up:
                print("  [WARN] Cameras do NOT appear upright (+Z up)! Try setting CAMERA_CONVENTION=nerfstudio or CAMERA_CONVENTION=opencv, or align your scene so gravity is +Z and floor is z=0.")

    if args.obs_dir:
        dep_files = sorted((args.obs_dir / "projection").glob("*-z.png"))
        print(f"\n=== 6. Metric Depth Check: {args.obs_dir / 'projection'} ===")
        if not dep_files:
            print("  [WARN] No *-z.png depth maps found.")
        else:
            from PIL import Image
            arr = np.asarray(Image.open(dep_files[0]))
            nz = arr[arr > 0]
            med_m = float(np.median(nz)) * 0.001 if len(nz) else 0.0
            ok_d = (arr.dtype == np.uint16) and (0.3 <= med_m <= 12.0)
            print(f"  {check_mark(ok_d)} Sample depth {dep_files[0].name}: dtype={arr.dtype}, shape={arr.shape}, median={med_m:.2f}m (n_files={len(dep_files)})")
            if not ok_d:
                print("  [WARN] Depth maps MUST be uint16 millimetres (1000 = 1.0 m) aligned to RGB!")


if __name__ == "__main__":
    main()
