#!/usr/bin/env python3
"""Unified Universal Hybrid Clean Entrypoint (Any Scene x Any Budget $0.50 .. $20+).

Executes the complete 4-stage scene-agnostic pipeline without overwriting any previous version:
  Stage 0 ($0 API) : prepare_hybrid_clean_inputs.py (Universal A/B large-object gate + near-camera occlusion guard + physical contact grounding)
  Stage 1 (~90% B) : run_hybrid_clean.py (100% unified with Clean Pure Astra: zero-hint prompt, crisp single photos, PIL/procedural PBR, AgX, milestones)
  Stage 2 (~10% B) : vlm_rescue_missing.py (Budget- & room-area-adaptive VLM visual discovery -> SAM3 -> 3-seed n032000_s020000 rescue)
  Stage 3 ($0 API) : calibrate_hybrid_clean.py (Strict relighting-pure AgX OCIO exposure + scalar material calibration, 0 raw photo pasting, 0 illegal emissive)
  [Optional] Blind Official Evaluation (`--eval-official`) strictly AFTER sealing final_calibrated.blend.
"""
import argparse
import json
import os
import subprocess
import sys
import time
from decimal import Decimal as D
from pathlib import Path

REPO = Path("/root/csz/yingbo/reconviagen-scene")
THIS_DIR = Path(__file__).resolve().parent
PYTHON = "/root/miniconda3/envs/reconscenenet/bin/python"
BLENDER = str(REPO / "outputs/scannetpp_demo_supervision_20261125/blender.sh")
EVAL_MILESTONES_TOOL = REPO / "outputs/pure_astra_scaling_clean/tools/eval_official_depth.py"
LD_EXTRA = "/root/csz/yingbo/aha3d_rgb_from_empty_20261120/tools_runtime/lib:/root/csz/yingbo/reconviagen-scene/outputs/remesh_bench_20260930/glshim"


def rd(p: Path):
    return json.loads(p.read_text())


def wr(p: Path, obj):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, indent=2) + "\n")


def compute_budget_split(total_budget: float, skip_rescue: bool = False) -> tuple[float, float, int]:
    """Continuous universal budget split for ANY total budget B."""
    if skip_rescue or total_budget < 0.70:
        return round(total_budget, 2), 0.0, 0
    if total_budget <= 1.5:
        vlm_cap = min(0.14, round(0.12 * total_budget, 2))
        max_rounds = 1
    elif total_budget <= 6.0:
        vlm_cap = min(0.32, round(0.08 * total_budget, 2))
        max_rounds = 2
    else:
        vlm_cap = min(0.60, round(0.06 * total_budget, 2))
        max_rounds = 2
    s1_budget = round(max(0.35, total_budget - vlm_cap), 2)
    return s1_budget, vlm_cap, max_rounds


def run_blind_official_eval(scene: str, final_blend: Path, eval_set_dir: Path, out_dir: Path, gpu: int):
    """Strictly post-seal blind official RGB PSNR + Official Depth@5cm/L1 + PBR audit."""
    out_dir.mkdir(parents=True, exist_ok=True)
    official_json = eval_set_dir / "official.json"
    ev_dir = eval_set_dir / "evidence"
    assert official_json.is_file() and ev_dir.is_dir(), f"Missing official eval set: {eval_set_dir}"

    # Render official held-out views via Blender Cycles GPU
    render_py = r'''
import bpy, json, math, sys
import numpy as np
from mathutils import Matrix
from pathlib import Path

args = sys.argv[sys.argv.index("--") + 1:]
off_json, ev_dir, out_dir = Path(args[0]), Path(args[1]), Path(args[2])
cams = json.loads(off_json.read_text())
out_dir.mkdir(parents=True, exist_ok=True)

s = bpy.context.scene
if not s.camera:
    cd = bpy.data.cameras.new("eval_cam")
    s.camera = bpy.data.objects.new("eval_cam", cd)
    s.collection.objects.link(s.camera)
s.camera.animation_data_clear()
s.camera.data.animation_data_clear()
s.render.use_persistent_data = True
s.render.engine = "CYCLES"
s.cycles.samples = 32
s.cycles.use_denoising = True
try:
    pref = bpy.context.preferences.addons["cycles"].preferences
    pref.compute_device_type = "CUDA"
    pref.refresh_devices()
    for d in pref.devices:
        d.use = (d.type == "CUDA")
    s.cycles.device = "GPU" if any(d.use for d in pref.devices) else "CPU"
except Exception:
    s.cycles.device = "CPU"
s.render.film_transparent = False
s.render.image_settings.file_format = "PNG"
s.render.image_settings.color_mode = "RGB"
s.render.image_settings.color_depth = "8"

for c in cams:
    k = c["K"]
    w0, h0 = int(c["width"]), int(c["height"])
    w = 960
    h = max(1, int(round(h0 * w / float(w0))))
    sx, sy = w / float(w0), h / float(h0)
    fx, fy, cx, cy = k[0][0] * sx, k[1][1] * sy, k[0][2] * sx, k[1][2] * sy
    s.camera.matrix_world = Matrix(c["c2w"]) @ Matrix.Diagonal((1, -1, -1, 1))
    cd = s.camera.data
    cd.type = "PERSP"; cd.sensor_fit = "HORIZONTAL"; cd.sensor_width = 36.0
    cd.lens = 36.0 * fx / w
    cd.shift_x = (w / 2.0 - cx) / w
    cd.shift_y = (cy - h / 2.0) * fx / fy / w
    cd.clip_start = 0.01; cd.clip_end = 200.0
    s.render.pixel_aspect_x = max(1.0, fy / fx); s.render.pixel_aspect_y = max(1.0, fx / fy)
    s.render.resolution_x = w; s.render.resolution_y = h; s.render.resolution_percentage = 100
    s.render.filepath = str(out_dir / (c["frame"] + ".png"))
    bpy.ops.render.render(write_still=True)

LIGHT_KW = ('light','lamp','bulb','led','strip','diffuser','screen','monitor','display','tv','indicator','sky','window','sun','emiss','glow','neon','fixture','louver','louvre','fluorescent','tube')
bad_em = []
for m in bpy.data.materials:
    if not m.use_nodes or not m.node_tree: continue
    if any(k in m.name.lower() for k in LIGHT_KW): continue
    bsdf = next((n for n in m.node_tree.nodes if n.type == "BSDF_PRINCIPLED"), None)
    if bsdf and "Emission Strength" in bsdf.inputs and (float(bsdf.inputs["Emission Strength"].default_value) > 0.05 or bsdf.inputs["Emission Strength"].is_linked):
        bad_em.append(m.name)
    elif any(n.type == "EMISSION" for n in m.node_tree.nodes):
        bad_em.append(m.name)

meshes = [o for o in bpy.data.objects if o.type == "MESH" and not o.hide_render]
(out_dir / "_official_meta.json").write_text(json.dumps({
    "view_transform": str(s.view_settings.view_transform),
    "exposure": round(float(s.view_settings.exposure), 3),
    "n_mesh_objects": len(meshes),
    "n_verts": int(sum(len(o.data.vertices) for o in meshes)),
    "n_lights": int(sum(1 for o in bpy.data.objects if o.type == "LIGHT" and not o.hide_render)),
    "n_images": len(bpy.data.images),
    "non_light_emissive_count": len(bad_em),
    "non_light_emissive_samples": bad_em[:10],
    "pbr_pass": (len(bad_em) == 0 and str(s.view_settings.view_transform) == "AgX"),
    "healthy_visible": sum(1 for o in bpy.data.collections["InHouse_Healthy"].objects if not o.hide_render) if "InHouse_Healthy" in bpy.data.collections else 0,
    "healthy_total": len(bpy.data.collections["InHouse_Healthy"].objects) if "InHouse_Healthy" in bpy.data.collections else 0,
    "rescued_visible": sum(1 for o in bpy.data.collections["InHouse_Rescued"].objects if not o.hide_render) if "InHouse_Rescued" in bpy.data.collections else 0,
}, indent=2))
'''
    import tempfile
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = str(gpu)
    env["LD_LIBRARY_PATH"] = f"{LD_EXTRA}:{env.get('LD_LIBRARY_PATH', '')}"

    off_imgs_dir = out_dir / "official"
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as tf:
        tf.write(render_py); rp = Path(tf.name)
    try:
        subprocess.run(
            ["bash", BLENDER, "-b", "-t", "6", "--disable-autoexec", str(final_blend),
             "--python-exit-code", "1", "-P", str(rp), "--", str(official_json), str(ev_dir), str(off_imgs_dir)],
            env=env, check=True, stdout=subprocess.DEVNULL,
        )
    finally:
        rp.unlink(missing_ok=True)

    # Compute exact Official PSNR using PIL + numpy
    import math
    import numpy as np
    from PIL import Image
    cams = rd(official_json)
    per_frame = []
    for c in cams:
        fr = c["frame"]
        rn = np.asarray(Image.open(off_imgs_dir / f"{fr}.png").convert("RGB"), dtype=np.float32)
        gt_p = ev_dir / f"{fr}.jpg"
        if not gt_p.is_file():
            gt_p = ev_dir / f"{fr}.JPG"
        gt = np.asarray(Image.open(gt_p).convert("RGB").resize((rn.shape[1], rn.shape[0]), Image.Resampling.LANCZOS), dtype=np.float32)
        mse = float(np.mean((rn - gt) ** 2))
        psnr = 99.0 if mse < 1e-9 else float(10.0 * math.log10((255.0 ** 2) / mse))
        per_frame.append({"frame": fr, "psnr_db": round(psnr, 3)})
    mean_psnr = round(float(np.mean([r["psnr_db"] for r in per_frame])), 3)

    # Official depth eval
    pred_npz = out_dir / "predicted_depth.npz"
    depth_json = out_dir / "official_depth.json"
    subprocess.run(
        ["bash", BLENDER, "-b", "-t", "6", "--disable-autoexec", str(final_blend),
         "--python-exit-code", "1", "-P", str(EVAL_MILESTONES_TOOL), "--", str(official_json), str(pred_npz)],
        env=env, check=True, stdout=subprocess.DEVNULL,
    )
    subprocess.run(
        [PYTHON, str(EVAL_MILESTONES_TOOL), str(eval_set_dir), str(pred_npz), str(depth_json), "--scene", scene],
        env=env, check=True,
    )
    pred_npz.unlink(missing_ok=True)

    dp = rd(depth_json)
    meta = rd(off_imgs_dir / "_official_meta.json")
    res = {
        "scene": scene,
        "n_views": len(per_frame),
        "official_mean_psnr_db": mean_psnr,
        "depth_5cm_pct": dp.get("depth_5cm_all_pct"),
        "depth_l1_cm": dp.get("depth_l1_cm"),
        "depth_cov_pct": dp.get("depth_cov_pct"),
        "meta": meta,
        "per_frame": sorted(per_frame, key=lambda x: x["psnr_db"]),
    }
    wr(out_dir / "official_summary.json", res)
    print(
        f"[OFFICIAL EVAL] {scene}: PSNR={mean_psnr:.3f} dB | depth@5cm={res['depth_5cm_pct']}% | "
        f"L1={res['depth_l1_cm']} cm | pbr_pass={meta['pbr_pass']} | bad_em={meta['non_light_emissive_count']}",
        flush=True,
    )
    return res


def main():
    ap = argparse.ArgumentParser(description="Universal Hybrid Clean 4-stage pipeline (any scene x any budget).")
    ap.add_argument("--scene", required=True)
    ap.add_argument("--budget", type=float, default=10.0)
    ap.add_argument("--milestones", type=str, default="1,3,5,10")
    ap.add_argument("--gpu", type=int, default=1)
    ap.add_argument("--rescue-gpus", type=str, default="1,2,3")
    ap.add_argument("--out-root", type=Path, default=REPO / "outputs/hybrid_clean_universal_v1")
    ap.add_argument("--raw-inputs", type=Path, default=None)
    ap.add_argument("--fg-inputs", type=Path, default=None)
    ap.add_argument("--skip-prep", action="store_true")
    ap.add_argument("--skip-rescue", action="store_true")
    ap.add_argument("--min-util", type=float, default=0.88)
    ap.add_argument("--eval-official", action="store_true")
    ap.add_argument("--eval-set", type=Path, default=None)
    args = ap.parse_args()

    t_all = time.time()
    scene = args.scene
    out_root = args.out_root.resolve()
    inputs_root = out_root / "inputs"
    scene_in = inputs_root / scene
    run_root = out_root / "runs" / f"{scene}_usd{int(args.budget) if args.budget == int(args.budget) else str(args.budget).replace('.', 'p')}"
    run_root.mkdir(parents=True, exist_ok=True)

    eval_set = args.eval_set or (REPO / "outputs/pure_astra_scaling_clean/eval_sets" / scene)
    forbidden_jsons = [p for p in (eval_set / "official.json", eval_set / "select.json") if p.is_file()]

    env = dict(os.environ)
    env["LD_LIBRARY_PATH"] = f"{LD_EXTRA}:{env.get('LD_LIBRARY_PATH', '')}"

    # Stage 0: Universal Input Prep + A/B Large-Object Gate + Contact Grounding
    if not args.skip_prep or not (scene_in / "base_foregrounds.blend").is_file():
        cmd0 = [PYTHON, str(THIS_DIR / "prepare_hybrid_clean_inputs.py"), "--scene", scene, "--out-dir", str(scene_in)]
        if args.raw_inputs:
            cmd0 += ["--raw-inputs", str(args.raw_inputs)]
        if args.fg_inputs:
            cmd0 += ["--fg-inputs", str(args.fg_inputs)]
        subprocess.run(cmd0, env=env, check=True)

    # Compute continuous budget allocation
    s1_budget, vlm_cap, max_rounds = compute_budget_split(args.budget, args.skip_rescue)
    req_ms = [float(x.strip()) for x in args.milestones.split(",") if x.strip()]
    s1_ms = sorted(set([m for m in req_ms if m < s1_budget] + [s1_budget]))
    print(f"[UNIVERSAL PLAN] {scene} total=${args.budget:.2f} -> Stage1=${s1_budget:.2f} (milestones={s1_ms}), Stage2_cap=${vlm_cap:.2f} (rounds<={max_rounds})", flush=True)

    # Stage 1: Unified Clean Astra Trajectory
    s1_dir = run_root / "stage1_astra"
    subprocess.run(
        [
            PYTHON, str(THIS_DIR / "run_hybrid_clean.py"),
            "--scene", scene,
            "--inputs-root", str(inputs_root),
            "--run-dir", str(s1_dir),
            "--budget", str(s1_budget),
            "--milestones", ",".join(str(m) for m in s1_ms),
            "--gpu", str(args.gpu),
            "--min-util", str(args.min_util),
        ],
        env=env, check=True,
    )
    s1_sum = rd(s1_dir / "summary.json")
    s1_spent = D(str(s1_sum["spent_usd"]))
    s1_blend = Path(s1_sum["final_blend"])

    # Stage 2: Budget- & Room-Area-Adaptive VLM-SAM3-n032000 Missing Small-Object Rescue
    rem_for_s2 = float(max(D("0"), D(str(args.budget)) - s1_spent))
    eff_s2_cap = round(min(rem_for_s2, max(vlm_cap, 0.25 if args.budget >= 3.0 else 0.12)), 2)
    s2_dir = run_root / "stage2_vlm_rescue"
    if not args.skip_rescue and eff_s2_cap >= 0.08 and max_rounds > 0:
        cmd2 = [
            PYTHON, str(THIS_DIR / "vlm_rescue_missing.py"),
            "--scene", scene,
            "--inputs-dir", str(scene_in),
            "--blend", str(s1_blend),
            "--out-dir", str(s2_dir),
            "--budget-cap", str(eff_s2_cap),
            "--max-rounds", str(max_rounds),
            "--gpus", args.rescue_gpus,
        ]
        if forbidden_jsons:
            cmd2 += ["--forbidden-json"] + [str(p) for p in forbidden_jsons]
        subprocess.run(cmd2, env=env, check=True)
        s2_sum = rd(s2_dir / "rescue_summary.json")
        s2_spent = D(str(s2_sum["total_vlm_usd"]))
        s2_blend = Path(s2_sum["out_blend"])
    else:
        s2_sum = {"skipped": True, "total_vlm_usd": "0", "total_rescued_passed": 0}
        s2_spent = D("0")
        s2_blend = s1_blend

    # Stage 3: $0-API Relighting-Pure Physical PBR Calibration
    s3_dir = run_root / "stage3_pbr_calib"
    cmd3 = [
        PYTHON, str(THIS_DIR / "calibrate_hybrid_clean.py"),
        "--scene", scene,
        "--inputs-dir", str(scene_in),
        "--blend", str(s2_blend),
        "--out-dir", str(s3_dir),
        "--gpu", str(args.gpu),
    ]
    if forbidden_jsons:
        cmd3 += ["--forbidden-json"] + [str(p) for p in forbidden_jsons]
    subprocess.run(cmd3, env=env, check=True)
    s3_sum = rd(s3_dir / "calibration_summary.json")
    calib_blend = Path(s3_sum["final_blend"])

    # Stage 3b: $0-API Training-Only Per-Object Local ROI Cycles PSNR Pruning
    s3b_dir = run_root / "stage3b_roi_prune"
    if not args.skip_rescue and int(s2_sum.get("total_rescued_passed", 0)) > 0:
        cmd3b = [
            PYTHON, str(THIS_DIR / "prune_rescued_roi.py"),
            "--scene", scene,
            "--inputs-dir", str(scene_in),
            "--rescue-dir", str(s2_dir),
            "--blend", str(calib_blend),
            "--out-dir", str(s3b_dir),
            "--gpu", str(args.gpu),
        ]
        if forbidden_jsons:
            cmd3b += ["--forbidden-json"] + [str(p) for p in forbidden_jsons]
        subprocess.run(cmd3b, env=env, check=True)
        s3b_sum = rd(s3b_dir / "prune_summary.json")
        final_blend = Path(s3b_sum["final_blend"])
    else:
        s3b_sum = {"skipped": True, "n_audited": 0, "n_kept": 0, "n_pruned": 0}
        final_blend = calib_blend

    # Optional Blind Official Evaluation (strictly post-seal!)
    off_sum = None
    if args.eval_official and eval_set.is_dir():
        off_sum = run_blind_official_eval(scene, final_blend, eval_set, run_root / "official_eval", args.gpu)

    total_spent = s1_spent + s2_spent
    summary = {
        "scene": scene,
        "budget_ceiling_usd": args.budget,
        "total_api_spent_usd": str(total_spent),
        "stage1_astra_usd": str(s1_spent),
        "stage2_vlm_rescue_usd": str(s2_spent),
        "stage3_pbr_calib_usd": "0",
        "elapsed_total_s": round(time.time() - t_all, 1),
        "stage0_audit": rd(scene_in / "static_gate_audit.json"),
        "stage1_summary": {k: s1_sum.get(k) for k in ("spent_usd", "turns", "stop_reason", "milestones_captured")},
        "stage2_summary": s2_sum,
        "stage3_summary": s3_sum,
        "stage3b_prune_summary": s3b_sum,
        "official_eval": off_sum,
        "final_blend": str(final_blend),
    }
    wr(run_root / "pipeline_summary.json", summary)
    print(f"=== [UNIVERSAL PIPELINE COMPLETE] {scene}: total_api=${total_spent:.3f}/${args.budget:.2f} -> {final_blend} ===", flush=True)


if __name__ == "__main__":
    main()
