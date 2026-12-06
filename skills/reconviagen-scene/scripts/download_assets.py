"""One-command private checkpoint & runtime installer for reconviagen-scene-skill.

Downloads all private checkpoints & runtime modules from GitHub Release `v1.0-assets`
of `nightgoodl/reconviagen-scene-skill` (requires `gh` authenticated with access to the private repo),
verifies SHA-256 checksums, reassembles the split 7.6 GB `base_reference` checkpoint,
unpacks `runtime_bundle.tar.gz`, and patches local machine paths in `resources.json` and `plan.json`.

Usage:
  python scripts/download_assets.py --dest /path/to/reconviagen-assets [--repo nightgoodl/reconviagen-scene-skill]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import tarfile
from pathlib import Path


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for ch in iter(lambda: f.read(1 << 22), b""):
            h.update(ch)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser(description="Download & verify private weights and runtime bundle from GitHub Release.")
    ap.add_argument("--dest", type=Path, required=True, help="Target root directory for unpacked checkpoints & runtime")
    ap.add_argument("--repo", default="nightgoodl/reconviagen-scene-skill", help="GitHub repo hosting the private release")
    ap.add_argument("--tag", default="v1.0-assets", help="Release tag name")
    ap.add_argument("--skip-download", action="store_true", help="Skip gh release download (re-verify & unpack existing dl/ dir)")
    args = ap.parse_args()

    dest = args.dest.expanduser().resolve()
    dl_dir = dest / "_downloads"
    dl_dir.mkdir(parents=True, exist_ok=True)

    if not args.skip_download:
        gh = shutil.which("gh")
        if not gh:
            raise RuntimeError("GitHub CLI (`gh`) not found in PATH. Install `gh` and run `gh auth login` first.")
        print(f"[download_assets] Downloading release {args.tag} from {args.repo} -> {dl_dir} ...", flush=True)
        subprocess.run(
            [gh, "release", "download", args.tag, "--repo", args.repo, "--dir", str(dl_dir), "--clobber"],
            check=True,
        )

    man_p = dl_dir / "assets_manifest.json"
    if not man_p.is_file():
        raise FileNotFoundError(f"Missing {man_p} in downloaded assets.")
    manifest = json.loads(man_p.read_text())

    print("[download_assets] Verifying SHA-256 checksums...", flush=True)
    for fname, meta in sorted(manifest.items()):
        fp = dl_dir / fname
        if not fp.is_file():
            raise FileNotFoundError(f"Missing asset: {fp}")
        got = sha256_file(fp)
        if got != meta["sha256"]:
            raise ValueError(f"SHA-256 mismatch on {fname}: expected {meta['sha256']}, got {got}")
        print(f"  [OK] {fname} ({fp.stat().st_size / 1e6:.1f} MB)", flush=True)

    # 1. Extract runtime_bundle.tar.gz into <dest>/runtime/
    rt_dir = dest / "runtime"
    rt_dir.mkdir(parents=True, exist_ok=True)
    print(f"[download_assets] Extracting runtime_bundle.tar.gz -> {rt_dir} ...", flush=True)
    with tarfile.open(dl_dir / "runtime_bundle.tar.gz", "r:gz") as tf:
        tf.extractall(rt_dir)

    # 2. Place checkpoints in <dest>/checkpoints/ and reassemble base_reference
    ckpt_dir = dest / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    n32_dst = ckpt_dir / "n032000_s020000_epoch14_step20000.ckpt"
    s1_dst = ckpt_dir / "stage1_shape_winner_epoch0_step0.ckpt"
    marco_dst = ckpt_dir / "marco_release.pth"
    base_dst = ckpt_dir / "base_reference_h232882_40k.ckpt"

    shutil.copy2(dl_dir / "n032000_s020000_epoch14_step20000.ckpt", n32_dst)
    shutil.copy2(dl_dir / "stage1_shape_winner_epoch0_step0.ckpt", s1_dst)
    shutil.copy2(dl_dir / "marco_release.pth", marco_dst)

    parts = sorted(dl_dir.glob("base_reference_h232882_40k.ckpt.part*"))
    if not parts:
        raise FileNotFoundError("Missing base_reference_h232882_40k.ckpt.part* chunks.")
    print(f"[download_assets] Reassembling {len(parts)} parts -> {base_dst} ...", flush=True)
    with base_dst.open("wb") as out_f:
        for pp in parts:
            with pp.open("rb") as in_f:
                shutil.copyfileobj(in_f, out_f, length=1 << 22)
    print(f"  [OK] Reassembled {base_dst.name} ({base_dst.stat().st_size / 1e9:.2f} GB)", flush=True)

    # 3. Patch local machine paths in MARCO resources.json & n032000 plan.json
    torch_hub = Path.home() / ".cache/torch/hub"
    res_json = rt_dir / "MARCO/conghui/configs/resources.json"
    if res_json.is_file():
        r_cfg = json.loads(res_json.read_text())
        r_cfg["machine"] = "local-installed"
        r_cfg["paths"]["marco_root"] = str((rt_dir / "MARCO").resolve())
        r_cfg["paths"]["marco_checkpoint"] = str(marco_dst.resolve())
        r_cfg["paths"]["torch_hub"] = str(torch_hub.resolve())
        res_json.write_text(json.dumps(r_cfg, indent=2))
        print(f"  [OK] Updated {res_json}", flush=True)

    plan_json = rt_dir / "eval_plans/n032000_s020000/plan.json"
    if plan_json.is_file():
        p_cfg = json.loads(plan_json.read_text())
        p_cfg["checkpoint"]["path"] = str(n32_dst.resolve())
        p_cfg["base_reference"]["path"] = str(base_dst.resolve())
        plan_json.write_text(json.dumps(p_cfg, indent=2))
        print(f"  [OK] Updated {plan_json}", flush=True)

    win_json = rt_dir / "eval_plans/winner.json"
    if win_json.is_file():
        w_cfg = json.loads(win_json.read_text())
        w_cfg["checkpoint"] = str(s1_dst.resolve())
        win_json.write_text(json.dumps(w_cfg, indent=2))
        print(f"  [OK] Updated {win_json}", flush=True)

    print("\n=== PRIVATE ASSETS INSTALLED SUCCESSFULLY! ===")
    print("Next: download the 4 public upstream packages (if not already on your machine):")
    print("  1. SAM-3D-Objects base weights (HF): huggingface-cli download facebook/sam-3d-objects --local-dir <dest>/public/sam-3d-objects")
    print("  2. SAM3 weights (HF/ModelScope)    : huggingface-cli download facebook/sam3 sam3.pt --local-dir <dest>/public/sam3")
    print("  3. DINOv2 ViT-L/14 reg4 (for MARCO): mkdir -p ~/.cache/torch/hub/checkpoints && wget -O ~/.cache/torch/hub/checkpoints/dinov2_vitl14_reg4_pretrain.pth https://dl.fbaipublicfiles.com/dinov2/dinov2_vitl14/dinov2_vitl14_reg4_pretrain.pth")
    print("  4. Blender 5.2.1 LTS Linux x64     : https://download.blender.org/release/Blender5.2/")
    print("\nThen export RECONVIAGEN_ASSETS=" + str(dest) + " and run `python scripts/doctor.py`!")


if __name__ == "__main__":
    main()
