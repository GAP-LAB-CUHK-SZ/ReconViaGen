#!/usr/bin/env python3
"""Unified Flagship Pipeline (`hybrid-articulated-v2`):
  Stage 0.5 : Visual Articulated-Object Router (zero chairs, word-boundary regex, 40-frame Manhattan-snapped OBB +
              z_floor grounding + wall-depth completion, budget-adaptive --major-only)
            + Parallel 0.6 mm Open3D Quadric Decimation (26x-37x smaller .blend, ~3.9x faster Cycles)
            + Semantic PBR Material Initialization ($0 API)
  Stage 1   : Budget-Metered GPT-6.2-Astra Articulated Parametric Authoring (with content-filter image skip
              + 180s socket timeout & session-id rotation guard)
  Stage 2   : v2.1 $0-API Depth-Residual Missing Small-Object Rescue (SAM3 + 3-seed n032000 + witness gate)
  Stage 3   : Physical PBR Calibration ($0 API) + Multi-View Delighting Vertex Albedo Bake on Rescued Props ($0 API)
  Stage D   : Optional $0-API Light & Scalar Material Color Calibration (`--run-stage-d`)
  Verify    : Blind Official Holdout Eval (optional) + Real 65% Open-Door/Open-Drawer Actuation Proof Render!
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from decimal import Decimal as D
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
SKILL_ROOT = HERE.parents[1]
sys.path.insert(0, str(SKILL_ROOT / "scripts"))
import _paths  # noqa: E402

REPO = _paths.get_repo()
HYBRID_DIR = SKILL_ROOT / "profiles/hybrid-clean-universal"
OUT_ROOT = REPO / "outputs/hybrid_articulated_v2"
PYTHON = sys.executable
PYTHON_STAGE_D = os.environ.get("STAGE_D_PYTHON", sys.executable)
BLENDER = str(_paths.get_blender())
LD_EXTRA = os.environ.get("BLENDER_LD_EXTRA", "")

sys.path.insert(0, str(HYBRID_DIR))
_eval_tools = REPO / "outputs/pure_astra_scaling_clean/tools"
if _eval_tools.is_dir():
    sys.path.insert(0, str(_eval_tools))
import run_hybrid_clean as rhc  # noqa: E402
try:
    import eval_milestones as em  # noqa: E402
except ImportError:
    em = None


def _blender_cmd(extra_args: list[str]) -> list[str]:
    return (["bash", BLENDER] if BLENDER.endswith(".sh") else [BLENDER]) + extra_args


VERIFY_ARTICULATION_BLENDER_PY = r'''
import bpy, json, math, sys
import numpy as np
from mathutils import Matrix, Vector
from pathlib import Path

args = sys.argv[sys.argv.index("--") + 1:]
cfg = json.loads(Path(args[0]).read_text())
blend_path = Path(cfg["blend_path"])
joints_path = Path(cfg["joints_path"])
out_dir = Path(cfg["out_dir"])
out_dir.mkdir(parents=True, exist_ok=True)
cams = cfg["cameras"]

bpy.ops.wm.open_mainfile(filepath=str(blend_path))
sc = bpy.context.scene
sc.view_settings.view_transform = "AgX"

if not sc.camera:
    cd = bpy.data.cameras.new("art_cam")
    sc.camera = bpy.data.objects.new("art_cam", cd)
    sc.collection.objects.link(sc.camera)
sc.render.engine = "CYCLES"
sc.cycles.samples = 20
sc.cycles.use_denoising = True
try:
    pref = bpy.context.preferences.addons["cycles"].preferences
    pref.compute_device_type = "CUDA"
    pref.refresh_devices()
    for d in pref.devices:
        d.use = (d.type == "CUDA")
    sc.cycles.device = "GPU" if any(d.use for d in pref.devices) else "CPU"
except Exception:
    sc.cycles.device = "CPU"
sc.render.image_settings.file_format = "PNG"
sc.render.film_transparent = False

def setup_cam(c, w=640):
    w0, h0 = int(c["width"]), int(c["height"])
    h = max(1, int(round(h0 * w / float(w0))))
    sx, sy = w / float(w0), h / float(h0)
    K = np.diag([sx, sy, 1.0]) @ np.asarray(c["K"], float)
    T = np.asarray(c["c2w"], float)
    sc.camera.matrix_world = Matrix((T @ np.diag([1, -1, -1, 1])).tolist())
    cd = sc.camera.data
    cd.type = "PERSP"; cd.sensor_fit = "HORIZONTAL"; cd.sensor_width = 36.0
    cd.lens = 36.0 * K[0, 0] / w
    cd.shift_x = (w / 2.0 - K[0, 2]) / w
    cd.shift_y = (K[1, 2] - h / 2.0) * K[0, 0] / K[1, 1] / w
    cd.clip_start = 0.01; cd.clip_end = 100.0
    sc.render.resolution_x = w; sc.render.resolution_y = h; sc.render.resolution_percentage = 100

# 1. Render Closed (0%) views
for c in cams:
    setup_cam(c)
    sc.render.filepath = str(out_dir / f"closed_{c['frame']}.png")
    bpy.ops.render.render(write_still=True)

# 2. Actuate every registered joint in articulated_joints.json to 65% open!
joints_raw = json.loads(joints_path.read_text()) if joints_path.is_file() else []
joints = joints_raw.get("joints", joints_raw) if isinstance(joints_raw, dict) else joints_raw
actuated = []
for j in (joints or []):
    if not isinstance(j, dict):
        continue
    oname = j.get("object_name") or j.get("part_object") or j.get("name")
    obj = bpy.data.objects.get(oname) if oname else None
    if obj is None:
        continue
    jtype = str(j.get("joint_type", "")).lower()
    axis = Vector(j.get("axis") or [0.0, 0.0, 1.0])
    if axis.length < 1e-6:
        axis = Vector((0.0, 0.0, 1.0))
    axis.normalize()
    frac = 0.65
    if "rev" in jtype or "hinge" in jtype:
        deg = float(j.get("open_delta_deg") or j.get("open_delta") or 65.0) * frac
        pivot = Vector(j.get("pivot_world") or obj.matrix_world.translation)
        R = Matrix.Translation(pivot) @ Matrix.Rotation(math.radians(deg), 4, axis) @ Matrix.Translation(-pivot)
        obj.matrix_world = R @ obj.matrix_world
        actuated.append({"name": oname, "type": "revolute", "applied_deg": round(deg, 1)})
    elif "pris" in jtype or "slid" in jtype:
        dist = float(j.get("open_delta_m") or j.get("open_delta") or 0.25) * frac
        if abs(dist) > 1.2:
            dist = dist * 0.01  # guard if cm mistakenly passed
        obj.matrix_world = Matrix.Translation(axis * dist) @ obj.matrix_world
        actuated.append({"name": oname, "type": "prismatic", "applied_m": round(dist, 3)})

bpy.context.view_layer.update()
bpy.ops.wm.save_as_mainfile(filepath=str(out_dir / "scene_opened_65pct.blend"), compress=True)

# 3. Render Opened (65%) views
for c in cams:
    setup_cam(c)
    sc.render.filepath = str(out_dir / f"open_{c['frame']}.png")
    bpy.ops.render.render(write_still=True)

(out_dir / "actuation_report.json").write_text(json.dumps({
    "n_declared_joints": len(joints or []),
    "n_actuated_objects": len(actuated),
    "actuated": actuated,
}, indent=2) + "\n")
print(f"[ARTICULATION PROOF OK] actuated={len(actuated)}/{len(joints or [])}")
'''


def patch_rhc_for_articulated(art_manifest_path: Path):
    """Monkey-patch run_hybrid_clean cleanly in-memory (no edits to frozen production script)."""
    man = json.loads(art_manifest_path.read_text())
    art_objs = man.get("articulated_objects") or []
    z_floor = man.get("z_floor")
    compact_list = [
        {
            "id": o["id"], "source": o["source"], "label": o["label"],
            "obb_center": o.get("obb_center"),
            "obb_size_cm_WDH": o.get("obb_size_cm", o["size_cm"]),
            "yaw_deg": o.get("yaw_deg", 0.0),
            "front_normal": o.get("front_normal"),
            "sits_on_floor": o.get("sits_on_floor", False),
            "bounds": o["bounds"],
            "articulation_kind": o["articulation_kind"], "ref_frame": o["ref_frame"],
            "movable_parts": o["movable_parts"],
        }
        for o in art_objs
    ]
    orig_build_prompt = rhc.build_system_prompt

    def patched_prompt(scene, budget_usd, n_cams, n_labels, n_healthy, n_suspect):
        base = orig_build_prompt(scene, budget_usd, n_cams, n_labels, n_healthy, n_suspect)
        art_block = (
            "\n\n### Stage 0.5 Articulated Objects Contract (MANDATORY — Exact Physical Dimensions + Real Joints!)\n"
            f"- Room observed floor plane: `z_floor = {z_floor} m`.\n"
            f"- `inputs/articulated_manifest.json` lists **{len(art_objs)} major rigid articulated objects** "
            "(cabinets, wardrobes, drawers, nightstands, fridges, microwaves, ovens, dishwashers, doors, windows) "
            "explicitly routed to YOU (GPT/Blender parametric modeling) instead of static voxel meshes:\n"
            f"```json\n{json.dumps(compact_list, indent=1)}\n```\n"
            "- **Strict Dimensional & Joint Authoring Rules**:\n"
            "  1. **Exact physical OBB & grounding (CRITICAL!)**: Use `obb_center`, `obb_size_cm_WDH` (`[Width, Depth, Height]` in cm), `yaw_deg`, `front_normal`, and `bounds` — and cross-check every object's real proportions visually in its `ref_frame` via `view_images`! Floor-standing objects (`sits_on_floor=true`: doors, wardrobes, fridges, lower cabinets, dishwashers) MUST sit flush on `z_floor` (never float 20–50 cm in the air!). Wall-backed cabinets/wardrobes MUST have realistic full depth reaching back to the wall behind them (35–60 cm, NEVER paper-thin 6–16 cm slabs!). Rotated objects MUST use `yaw_deg` + `obb_size_cm_WDH` (NEVER bloated world-axis AABBs!).\n"
            "  2. **Separate static body vs movable parts**: NEVER join doors, drawers, or hinged lids into the static carcass mesh! Each movable door (`*_door_*`), drawer (`*_drawer_*`), or lid (`*_lid_*`) MUST be its own named Blender object (with handle & door decals joined ONLY with that door/drawer) whose pivot sits cleanly on the real hinge edge (`revolute`) or slides along `front_normal` (`prismatic`), with realistic interior cavity/shelves behind doors.\n"
            "  3. Keep every articulated object in its **photographed resting state (usually closed)** inside `scene.blend`, AND write **`articulated_joints.json`** in your working directory (`work/articulated_joints.json`):\n"
            '     `{"joints": [{"object_name": "<exact Blender object name>", "parent_id": "<manifest label/id>", "joint_type": "revolute"|"prismatic", "axis": [ax, ay, az], "pivot_world": [px, py, pz], "open_delta_deg": 75.0 (for revolute) or "open_delta_m": 0.28 (for prismatic)}]}`\n'
            "  4. Respect `InHouse_Healthy` foregrounds (never bury countertop/tabletop objects!).\n"
        )
        return base + art_block

    rhc.build_system_prompt = patched_prompt


def main():
    ap = argparse.ArgumentParser(description="Unified Flagship Hybrid-Articulated-v2 Reconstruction Pipeline")
    ap.add_argument("--scene", required=True, help="Scene ID (e.g. a9e4791c7e)")
    ap.add_argument("--inputs-dir", type=Path, default=None, help="Stage-0 inputs dir (default: outputs/hybrid_clean_scaling/inputs/<scene>)")
    ap.add_argument("--out-root", type=Path, default=OUT_ROOT, help="Output root directory")
    ap.add_argument("--eval-dir", type=Path, default=None, help="Holdout eval dir (default: outputs/pure_astra_scaling_clean/eval_sets/<scene>)")
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--budget", type=float, default=1.00, help="Total API ceiling USD (Stage 0.5 + Stage 1)")
    ap.add_argument("--force-stage05", action="store_true")
    ap.add_argument("--no-articulated", action="store_true", help="Disable Stage 0.5 articulated routing (pure static hybrid)")
    ap.add_argument("--all-articulated", action="store_true", help="Include minor items (laptops/bins) even at budget <= $1.50")
    ap.add_argument("--no-decimate", action="store_true", help="Disable 0.6mm Open3D quadric decimation")
    ap.add_argument("--no-rescue-v2", action="store_true", help="Disable v2.1 $0-API missing small-object depth rescue")
    ap.add_argument("--rescue-gpus", type=str, default="", help="Comma-separated GPU IDs for 3-seed SAM3D rescue (default: --gpu)")
    ap.add_argument("--run-stage-d", action="store_true", help="Also run $0-API Stage D light+scalar color calibration")
    ap.add_argument("--room-dir", type=Path, default=None, help="Optional room directory for Stage D color projection")
    ap.add_argument("--obs-dir", type=Path, default=None, help="Optional observations directory for Stage D color projection")
    ap.add_argument("--skip-eval", action="store_true", help="Skip blind holdout evaluation")
    ap.add_argument("--out-tag", type=str, default="")
    args = ap.parse_args()

    sc = args.scene
    t0 = time.time()
    src_in = (args.inputs_dir or (REPO / f"outputs/hybrid_clean_scaling/inputs/{sc}")).resolve()
    eval_dir = (args.eval_dir or (REPO / f"outputs/pure_astra_scaling_clean/eval_sets/{sc}")).resolve()
    out_root = args.out_root.resolve()
    suffix = f"_{args.out_tag}" if args.out_tag else ""
    art_inputs_root = out_root / f"inputs_art{suffix}"
    art_in = art_inputs_root / sc
    run_dir = out_root / "runs" / f"{sc}{suffix}"
    s1_dir = run_dir / "stage1_astra"
    r2_dir = run_dir / "stage2_rescue_v2"
    s3_dir = run_dir / "stage3_calibrate"
    ev_dir = run_dir / "blind_official_eval"
    proof_dir = run_dir / "articulation_proof"

    do_decimate = not args.no_decimate
    do_rescue = not args.no_rescue_v2
    major_only = (args.budget <= 1.50) and (not args.all_articulated)

    if args.no_articulated:
        art_in = src_in
        art_inputs_root = src_in.parent
        man = {"articulated_objects": [], "stage05_api_usd": "0"}
    elif (art_in / "articulated_manifest.json").is_file() and (art_in / "base_foregrounds.blend").is_file() and not args.force_stage05:
        print(f"=== [{sc}] STEP 1/6: Reusing existing Stage 0.5 Articulated Manifest ===", flush=True)
        man = json.loads((art_in / "articulated_manifest.json").read_text())
    else:
        print(f"=== [{sc}] STEP 1/6: Stage 0.5 Articulated Router (major_only={major_only}, decimate={do_decimate}) ===", flush=True)
        cmd05 = [
            PYTHON, "-u", str(HERE / "stage05_articulated_router.py"),
            "--scene", sc,
            "--src-inputs-dir", str(src_in),
            "--out-inputs-dir", str(art_in),
        ]
        if do_decimate:
            cmd05.append("--decimate")
        if major_only:
            cmd05.append("--major-only")
        subprocess.run(cmd05, check=True)
        man = json.loads((art_in / "articulated_manifest.json").read_text())

    s05_usd = float(man.get("stage05_api_usd") or 0.0)
    s1_budget = round(max(0.50, args.budget - s05_usd), 4)
    print(f"=== [{sc}] STEP 2/6: Stage 1 Articulated-GPT Authoring (budget=${s1_budget:.3f}, total ceiling=${args.budget:.2f}) ===", flush=True)

    if not args.no_articulated and (art_in / "articulated_manifest.json").is_file():
        patch_rhc_for_articulated(art_in / "articulated_manifest.json")
    # Also ensure articulated_manifest.json is symlinked into work/inputs/ before run_agent uses it
    s1_wi = s1_dir / "work" / "inputs"
    # Monkey-patch Path.symlink_to or pre-copy inside run_agent? Even cleaner: hook WorkspaceGuard.__init__!
    orig_wg_init = rhc.WorkspaceGuard.__init__
    def patched_wg_init(self, work_dir, canonical_inputs_dir):
        orig_wg_init(self, work_dir, canonical_inputs_dir)
        src_m = Path(canonical_inputs_dir) / "articulated_manifest.json"
        dst_m = Path(work_dir) / "inputs" / "articulated_manifest.json"
        if src_m.is_file() and not dst_m.exists():
            dst_m.symlink_to(src_m)
    rhc.WorkspaceGuard.__init__ = patched_wg_init

    # Cap per-call socket timeout at 180s & rotate session-id on timeout so a stalled sticky backend never hangs 48m!
    import urllib.request as _ur
    import uuid as _uuid
    _orig_urlopen = _ur.urlopen
    def _fast_urlopen(req, *uargs, **ukwargs):
        if "timeout" in ukwargs and ukwargs["timeout"] and ukwargs["timeout"] > 180:
            ukwargs["timeout"] = 180
        return _orig_urlopen(req, *uargs, **ukwargs)
    _ur.urlopen = _fast_urlopen

    # Gracefully skip any single image rejected by upstream image moderation instead of crashing
    orig_client_call = rhc.MeteredClient.call
    def patched_client_call(self, history, *cargs, **ckwargs):
        try:
            return orig_client_call(self, history, *cargs, **ckwargs)
        except Exception as e:
            if "timed out" in str(e).lower():
                self.session_id = str(_uuid.uuid4())
                self.turn_idx -= 1
                print("[ART-AB] Socket timed out; rotated session-id and retrying...", flush=True)
                return orig_client_call(self, history, *cargs, **ckwargs)
            if "400" in str(e):
                stripped = 0
                for item in reversed(history):
                    if item.get("role") == "user" and isinstance(item.get("content"), list):
                        new_c = []
                        for part in item["content"]:
                            if isinstance(part, dict) and part.get("type") == "input_image":
                                stripped += 1
                            else:
                                new_c.append(part)
                        if stripped:
                            new_c.append({"type": "input_text", "text": f"[{stripped} image(s) skipped due to upstream content filter; inspect other views or numeric stats instead.]"})
                            item["content"] = new_c
                            break
                if stripped:
                    self.turn_idx -= 1
                    print(f"[ART-AB] Stripped {stripped} rejected image(s) from last user image message and retrying...", flush=True)
                    return patched_client_call(self, history, *cargs, **ckwargs)
            raise
    rhc.MeteredClient.call = patched_client_call

    rhc.run_agent(
        scene=sc,
        inputs_root=art_inputs_root,
        budget_usd=s1_budget,
        milestones=[s1_budget],
        gpu=args.gpu,
        run_dir=s1_dir,
        max_turns=24,
        smoke=False,
    )
    s1_sum = json.loads((s1_dir / "summary.json").read_text())
    s1_blend = Path(s1_sum["final_blend"])
    s1_usd = float(s1_sum.get("spent_usd") or s1_sum.get("total_spent_usd") or 0.0)

    forbidden = [str(p) for p in (eval_dir / "official.json", eval_dir / "select.json") if p.is_file()]
    stage3_in_blend = s1_blend
    rescue_sum = None
    if do_rescue:
        print(f"=== [{sc}] STEP 2b: v2.1 $0-API Missing Small-Object Depth Rescue ===", flush=True)
        rgpus = args.rescue_gpus or str(args.gpu)
        subprocess.run([
            PYTHON, "-u", str(HERE / "depth_rescue_missing_v2.py"),
            "--scene", sc,
            "--inputs-dir", str(art_in),
            "--blend", str(s1_blend),
            "--out-dir", str(r2_dir),
            "--gpus", rgpus,
            "--max-objs", "8",
            "--forbidden-json", *forbidden,
        ], check=True)
        if (r2_dir / "rescue_summary.json").is_file():
            rescue_sum = json.loads((r2_dir / "rescue_summary.json").read_text())
        if (r2_dir / "scene_plus_rescued.blend").is_file():
            stage3_in_blend = r2_dir / "scene_plus_rescued.blend"

    print(f"=== [{sc}] STEP 3/6: Stage 3 Physical PBR Calibration ($0 API) ===", flush=True)
    subprocess.run([
        PYTHON, "-u", str(HYBRID_DIR / "calibrate_hybrid_clean.py"),
        "--scene", sc,
        "--inputs-dir", str(art_in),
        "--blend", str(stage3_in_blend),
        "--out-dir", str(s3_dir),
        "--gpu", str(args.gpu),
        "--forbidden-json", *forbidden,
    ], check=True)
    final_blend = s3_dir / "final_calibrated.blend"

    if do_rescue and rescue_sum and int(rescue_sum.get("total_rescued_passed") or 0) > 0:
        print(f"=== [{sc}] STEP 3b: v2.1 $0-API Multi-View Delighting Bake on {rescue_sum['total_rescued_passed']} Rescued Objects ===", flush=True)
        baked_blend = s3_dir / "final_calibrated_baked.blend"
        subprocess.run([
            PYTHON, "-u", str(HERE / "bake_rescued_colors.py"),
            "--inputs-dir", str(art_in),
            "--rescue-dir", str(r2_dir),
            "--blend", str(final_blend),
            "--out-blend", str(baked_blend),
            "--work-dir", str(r2_dir / "bake_work"),
            "--gpu", str(args.gpu),
            "--forbidden-json", *forbidden,
        ], check=True)
        if baked_blend.is_file():
            final_blend = baked_blend

    total_usd = round(s05_usd + s1_usd, 4)
    ev = {"official_psnr_db": 0.0, "official_depth_5cm_pct": 0.0, "official_depth_l1_cm": 0.0, "audit": {}}
    if (not args.skip_eval) and (em is not None) and (eval_dir / "official.json").is_file():
        print(f"=== [{sc}] STEP 4/6: Blind Official Holdout Evaluation ===", flush=True)
        ev = em.eval_one_blend(
            sc, final_blend, ev_dir,
            {"tag": "hybrid_articulated_v2", "actual_spent_usd": total_usd, "actual_uncached_equiv_usd": 0.0, "turn": int(s1_sum.get("turns") or 0)},
            args.gpu,
        )

    print(f"=== [{sc}] STEP 5/5: Real Open-Door / Open-Drawer Articulation Proof Render ===", flush=True)
    cams_all = json.loads((art_in / "cameras.json").read_text())
    # Pick up to 4 unique reference views observing the articulated objects
    pick_frs = []
    for o in man.get("articulated_objects", []):
        fr = o.get("ref_frame")
        if fr and fr in cams_all and fr not in pick_frs:
            pick_frs.append(fr)
        if len(pick_frs) >= 4:
            break
    if not pick_frs:
        pick_frs = sorted(cams_all.keys())[::max(1, len(cams_all) // 4)][:4]
    pick_cams = [{"frame": fr, **cams_all[fr]} for fr in pick_frs]
    joints_p = s1_dir / "work" / "articulated_joints.json"

    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    if LD_EXTRA:
        env["LD_LIBRARY_PATH"] = f"{LD_EXTRA}:{env.get('LD_LIBRARY_PATH', '')}"
    proof_dir.mkdir(parents=True, exist_ok=True)
    cfg = {"blend_path": str(final_blend), "joints_path": str(joints_p), "out_dir": str(proof_dir), "cameras": pick_cams}
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as tc, \
         tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as tp:
        json.dump(cfg, tc); cfg_p = Path(tc.name)
        tp.write(VERIFY_ARTICULATION_BLENDER_PY); py_p = Path(tp.name)
    try:
        subprocess.run(
            _blender_cmd(["-b", "-t", "4", "--disable-autoexec", "--python-exit-code", "1", "-P", str(py_p), "--", str(cfg_p)]),
            env=env, check=True, stdout=subprocess.DEVNULL,
        )
    finally:
        cfg_p.unlink(missing_ok=True); py_p.unlink(missing_ok=True)

    act_rep = json.loads((proof_dir / "actuation_report.json").read_text()) if (proof_dir / "actuation_report.json").is_file() else {}
    # Build side-by-side GT | Closed (0%) | Opened (65%) visual proof board
    tw, th, hdr = 400, 268, 36
    board = Image.new("RGB", (3 * tw + 16, hdr + len(pick_cams) * (th + 24)), (16, 18, 22))
    dr = ImageDraw.Draw(board)
    dr.text(
        (10, 10),
        f"{sc} Articulated-GPT ($1) | Official PSNR={ev['official_psnr_db']:.2f} dB, D@5cm={ev['official_depth_5cm_pct']:.1f}% | "
        f"Actuated Joints={act_rep.get('n_actuated_objects', 0)}/{act_rep.get('n_declared_joints', 0)} (GT | Closed 0% | Opened 65%)",
        fill=(255, 225, 120),
    )
    for i, c in enumerate(pick_cams):
        fr = c["frame"]
        y0 = hdr + i * (th + 24)
        dr.text((10, y0 + 2), f"View {i+1}: {fr}", fill=(220, 235, 255))
        for ci, p in enumerate([art_in / "images" / f"{fr}.jpg", proof_dir / f"closed_{fr}.png", proof_dir / f"open_{fr}.png"]):
            if p.is_file():
                im = Image.open(p).convert("RGB").resize((tw, th), Image.Resampling.LANCZOS)
                board.paste(im, (4 + ci * (tw + 4), y0 + 20))
    proof_jpg = proof_dir / f"articulation_proof_{sc}.jpg"
    board.save(proof_jpg, quality=90)

    sd_summary = None
    if args.run_stage_d:
        print(f"=== [{sc}] STEP 6/6: Stage D Color Projection ($0 API) ===", flush=True)
        sd_dir = run_dir / "stage_d"
        room_dir = (args.room_dir or (REPO / f"outputs/hybrid_clean_scaling/room_dirs/{sc}")).resolve()
        obs_dir = (args.obs_dir or (REPO / f"outputs/hybrid_clean_scaling/obs/{sc}")).resolve()
        subprocess.run([
            PYTHON_STAGE_D, "-u",
            str(SKILL_ROOT / "scripts/project_colors.py"),
            "--room-dir", str(room_dir),
            "--blend", str(final_blend if do_rescue else s1_blend),
            "--obs-dir", str(obs_dir),
            "--out-dir", str(sd_dir),
            "--gpu", str(args.gpu),
        ], check=True)
        if (sd_dir / "colorproj_summary.json").is_file():
            sd_summary = json.loads((sd_dir / "colorproj_summary.json").read_text())

    summary = {
        "scene": sc,
        "total_api_usd": total_usd,
        "stage05_usd": s05_usd,
        "stage1_usd": s1_usd,
        "decimated": bool(do_decimate),
        "major_only": bool(major_only),
        "rescue_v2_enabled": bool(do_rescue),
        "final_blend_mb": round(final_blend.stat().st_size / (1024 * 1024), 1),
        "n_articulated_routed_to_gpt": man.get("n_articulated_for_gpt"),
        "n_inhouse_rerouted": man.get("n_inhouse_rerouted_to_gpt"),
        "inhouse_rerouted_names": man.get("inhouse_rerouted_names"),
        "actuation": act_rep,
        "rescue_v2": rescue_sum,
        "official_eval": ev,
        "stage_d_psnr": (sd_summary.get("official_after") or {}).get("mean_psnr_db") if sd_summary else None,
        "proof_jpg": str(proof_jpg),
        "elapsed_s": round(time.time() - t0, 1),
    }
    (run_dir / "ab_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    sd_str = f" | StageD={summary['stage_d_psnr']:.2f} dB" if summary["stage_d_psnr"] is not None else ""
    print(
        f"\n[ARTICULATED AB DONE] {sc}: Stage3={ev['official_psnr_db']:.2f} dB{sd_str} | D@5cm={ev['official_depth_5cm_pct']:.1f}% | "
        f"L1={ev['official_depth_l1_cm']:.2f} cm | PBR={(ev.get('audit') or {}).get('pbr_pass')} | "
        f"joints={act_rep.get('n_actuated_objects', 0)}/{act_rep.get('n_declared_joints', 0)} | "
        f"blend={summary['final_blend_mb']}MB | usd=${total_usd:.3f} | elapsed={summary['elapsed_s']:.0f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
