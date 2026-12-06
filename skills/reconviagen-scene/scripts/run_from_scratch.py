"""100% FROM-SCRATCH $1.00/room pipeline (v2 FIXED) under the budget-scaled scannetpp-room-reconstruction skill.
ZERO old shells, ZERO old Astra blends!

FIXES in v2:
  1. Stage A receives exact `fg_clearance.json` bounding boxes of all small/medium foreground objects so
     walls/partitions/mirrors NEVER bury countertop/wall-mounted objects (like toothbrushes & soap dispenser).
  2. `build_from_scratch.py` runs an automated Shell-vs-Foreground Encroachment Audit after EVERY stage and
     feeds any buried foreground objects right into Stage B / Stage C prompts to force immediate wall trimming!
  3. Provides right-handed `stencil_text(...)` helper so procedural locker/bin labels are NEVER mirrored (`S0X`).
  4. Instructs Stage B / Stage C to PRESERVE healthy upright in-house small foregrounds (`water kettle`,
     `microwave`, `coffee maker`, `trash bin`, `toothbrushes`, `soap dispenser`, `boxes`, `umbrellas`) and ONLY
     replace individually verified broken/holey meshes (e.g., holey toilet lid, twisted TP roll, pitted sink,
     perforated lockers/towels).
"""
import json, os, re, shutil, sys
from decimal import Decimal
from pathlib import Path

SK = Path(__file__).resolve().parent
if str(SK) not in sys.path:
    sys.path.insert(0, str(SK))

from _paths import get_blender, get_repo
from room_budget import RoomBudget, write
from metered_room_review import author_code
import automatic_room_reviews as arr
import room_cost_report as rcr

REPO = get_repo()
RUN = Path(os.environ.get("ROOM_RUN_ROOT", str(REPO / "outputs/scannetpp_from_scratch")))
BLENDER = get_blender()
RENDER_MULTI = SK / "render_multi.py"
BUILD_SCRATCH = SK / "build_from_scratch.py"

API_CONTRACT = """Editable Blender-Python From-Scratch Modeling API (output ONLY valid Python statements; NO import/with/bpy/files):
- mat(key, '#RRGGBB', kind='paint', rough=0.55, metal=0.0, emission=0.0, alpha=1.0, tile_scale=3.0)
  kinds: paint, plaster, wood, tile (true 2D tile+grout grid on both walls & floors!), steel, glass, mirror (real metallic reflection!), plastic, ceramic, cloth, carpet, vinyl, stone, paper, emission.
- tex_mat(key, w=256, h=256, draw_fn=fn, bg='#CCCCCC', rough=0.50, metal=0.0, emission=0.0, bump_strength=0.03, repeat=(1.0,1.0)) : create a crisp UV-mapped 2D texture material (pure procedural/programmatic canvas, NO raw photo pasting!). `fn(c)` draws on canvas `c` using: `c.fill(hex)`, `c.rect(x0,y0,x1,y1,hex,border=None,border_w=2)` (float 0..1 or pixel coords), `c.circle(cx,cy,r,hex)`, `c.line(x0,y0,x1,y1,hex,width=2)`, `c.gradient(c_top,c_bot,axis='y')`, `c.stripes(axis='x',count=16,c1,c2,jitter=0.04)`, `c.grid(nx,ny,c_bg,c_line,line_w=2,vary=0.04)`, `c.noise(strength=0.06,scale=12,anisotropic=(1,1))`, `c.bars(x0,y0,x1,y1,n_lines=6,color)`, or raw NumPy `c.arr` (h,w,3 float32 sRGB 0..1). Ideal for posters, whiteboards, monitor displays, wood planks, modular carpet tiles, fabric weaves, signage, and instrument panels!
- decal(name, center, normal, size_wh, m, up=None) : place a crisp, guaranteed non-mirrored UV [0..1]x[0..1] textured quad in WORLD coords (`size_wh=(width_m, height_m)`, `normal` outward toward viewer). Use with `tex_mat(...)` for wall posters, whiteboards, monitor screens, safety markings, and labels!
- obj(name, at=(0,0,0), yaw=0) : start a selectable object; yaw degrees CCW around +Z; use at=(0,0,0) for direct world coords.
- box(name, p, s, m, bevel=0.0, r=(0,0,0)) : center p, FULL dimensions s, Euler r degrees.
- soft(name, p, s, m, power=0.48, r=(0,0,0)) : rounded superellipsoid.
- rod(name, a, b, diam, m, diam2=None) : cylinder from a to b.
- tube(name, path, diam, m, closed=False) : swept curved tube/hose/rail.
- lathe(name, p, rz, m, r=(0,0,0)) : surface of revolution; rz = [(radius, local_z), ...].
- prism(name, xy, z0, z1, m) : extruded 2D polygon from z0 to z1.
- mesh(name, verts, faces, m, smooth=False) : custom curved/draped mesh.
- cabinet(name, center, size, yaw, mat_body, mat_door, mat_handle, n_doors=2, door_gap=0.004, open_angles=None, plinth_h=0.0, shelves=2, handle_pos='mid', handle_len=0.14, open_top=False) : 100% gravity-vertical (+Z) cabinet carcass + shelves + beveled hinged doors + handles (`size`=(width_X, depth_Y, height_Z), local +Y is front door face, `open_angles`=(left_deg, right_deg) pivots each door cleanly around its TRUE outer vertical hinge edge!). ALWAYS use `cabinet(...)` for photographed kitchen cabinets, wardrobes, and metal lockers instead of ad-hoc floating door panels! CRITICAL: Pass `open_top=True` (and `shelves=0`) on any base cabinet directly beneath a recessed sink/basin or cooktop so its carcass top panel NEVER seals the sink bowl!
- stencil_text(name, text, center, normal, height, m, extrude=0.002, up=None) : place crisp, GUARANTEED NON-MIRRORED 3D text in WORLD coords (`center`=(x,y,z) slightly proud of surface, `normal`=(nx,ny,nz) outward vector pointing TOWARD the room/viewer; pass `up` for horizontal lids!). ALWAYS use `stencil_text(...)` instead of hand-drawn `tube()` letters so text is never backwards!
- light(name, p, target, power, size=(w,h), color=(r,g,b)) : ADDS a new rectangular AREA light (Watts, linear RGB 0-1) on top of existing lights! Check current lights first; do NOT stack redundant lights without scaling or removing old ones.
- point(name, p, power, color=(r,g,b), radius=0.05) : ADDS a new POINT light.
- sun(name, direction, power=3.0, color=(r,g,b), angle=2.0) : ADDS a new SUN light.
- remove_light(name_substr) : disable/remove matching existing light(s) before replacing them.
- edit_light(name_substr, power=None, power_gain=None, color=None, color_mult=None) : retune matching existing light(s) cleanly without adding duplicate lamps!
- set_world('#RRGGBB', strength=0.25) : background world tint/strength.
- set_exposure(val) : Blender exposure (-2.0 to +2.0).
- hide_objects([id_or_tag, ...]) : hide ONLY verified broken/holey/distorted in-house foreground meshes you are replacing.
- unhide_objects([id_or_tag, ...]) : restore a previously hidden in-house foreground mesh.
- hide_astra(name_substr) : hide a previously authored Astra object (from Astra Objects list) before replacing/trimming it.
- edit_material(name_substr, color='#RRGGBB', rough=None, metal=None, emission=None, color_gain=(r,g,b)) : retune ANY existing Astra material (from Current Materials list) color/roughness/emission cleanly without stacking thin boxes on top!
- scale_existing_lights(gain=1.0, color_mult=(r,g,b)) : rescale energy and warm/cool tint of ALL existing lights.
- adjust_object(id_or_tag, offset=(dx,dy,dz), scale=(sx,sy,sz), rotation_deg=(rx,ry,rz), rgb_gain=(gr,gg,gb)) : align misaligned/floating foreground meshes cleanly (offset up to 0.45m, rotation up to 45 deg, near-uniform scale in [0.80, 1.25], optional rgb_gain tint).
Math functions (sin, cos, pi, sqrt, atan2, radians, degrees, np) and Python loops/helpers are available. All coordinates metric, +Z up."""

def render_splits(budget, blend, rdir, out_root, splits, gpu, prefix):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu))
    pair_args = []
    for sp in splits:
        out_s = out_root / sp
        out_s.mkdir(parents=True, exist_ok=True)
        pair_args.extend([rdir / f"{sp}.json", out_s])
    budget.command(
        f"{prefix}-render-{'-'.join(splits)}",
        [BLENDER, "-b", "-t", "4", "--disable-autoexec", blend, "--python-exit-code", "1",
         "-P", RENDER_MULTI, "--", *pair_args],
        gpu=True, seconds=240, log=out_root / f"render-{prefix}.log", env=env
    )

def build_and_eval(budget, rdir, stage_name, code_files, gpu):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu))
    sd = rdir / stage_name
    sd.mkdir(exist_ok=True)
    blend = sd / "scene.blend"
    budget.command(
        f"{stage_name}-build",
        [BLENDER, "-b", "-t", "4", "--disable-autoexec", "--python-exit-code", "1",
         "-P", BUILD_SCRATCH, "--", rdir, blend, *code_files],
        gpu=False, seconds=180, log=sd / "build.log", env=env
    )
    render_splits(budget, blend, rdir, sd, ("review", "detail", "select"), gpu, stage_name)
    arr.boards(rdir, sd, "review", sd / "after_review", max_per_board=6)
    arr.boards(rdir, sd, "detail", sd / "after_detail", max_per_board=6)
    worst_list = arr.worst_board(rdir, sd, ("review", "detail"), sd / "worst_views.jpg", top_k=6)
    (sd / "worst_views.json").write_text(json.dumps(worst_list, indent=1))
    sel_m = arr.compare(rdir, sd, "select")
    rev_m = arr.compare(rdir, sd, "review")
    det_m = arr.compare(rdir, sd, "detail")
    enc = json.loads((sd / "encroachment_audit.json").read_text()) if (sd / "encroachment_audit.json").exists() else []
    grav = json.loads((sd / "gravity_audit.json").read_text()) if (sd / "gravity_audit.json").exists() else []
    ss_aud = json.loads((sd / "scale_support_audit.json").read_text()) if (sd / "scale_support_audit.json").exists() else []
    return blend, sel_m, rev_m, det_m, enc, grav, ss_aud

def _has_real_script_code(txt: str, stage_name: str) -> bool:
    code_lines = [ln.strip() for ln in txt.splitlines() if ln.strip() and not ln.strip().startswith("#")]
    if len(code_lines) < 2:
        return False
    if stage_name == "stage-a-shell":
        return ("obj(" in txt) and (("box(" in txt) or ("poly_extrude(" in txt))
    return True

def safe_author_and_build(budget, rdir, stage_name, prompt, boards, existing_files, script_filename, gpu, max_usd, min_left, output_cap=5200):
    sd = rdir / stage_name
    sd.mkdir(exist_ok=True)
    script_path = sd / script_filename
    reused_script = False
    if script_path.exists() and _has_real_script_code(script_path.read_text(errors="ignore"), stage_name):
        print(f"[{rdir.name}] Reusing existing receipted {stage_name}/{script_filename}...", flush=True)
        code_txt = script_path.read_text()
        reused_script = True
    else:
        try:
            code_txt = author_code(budget, stage_name, prompt, boards, max_usd=max_usd, minimum_left=min_left, output_cap=output_cap, reasoning_effort="medium")
        except RuntimeError as exc:
            if "incomplete" not in str(exc).lower():
                raise
            print(f"[{rdir.name}] {stage_name} hit output token limit, retrying once concisely (reasoning=low)...", flush=True)
            concise_prompt = prompt + "\nIMPORTANT: Keep your Python script VERY concise (under 180 lines) using compact helper loops so it fits well inside the output token limit."
            retry_max = min(max_usd + Decimal("0.16"), budget.remaining() - Decimal("0.02"))
            retry_min = min(min_left, Decimal("0.02"))
            code_txt = author_code(budget, stage_name + "-compact", concise_prompt, boards, max_usd=retry_max, minimum_left=retry_min, output_cap=max(output_cap, 9600), reasoning_effort="low")
        script_path.write_text(code_txt)
    blend = sd / "scene.blend"
    if reused_script and blend.is_file() and (sd / "encroachment_audit.json").is_file() and (sd / "worst_views.jpg").is_file():
        sel_m = arr.compare(rdir, sd, "select")
        rev_m = arr.compare(rdir, sd, "review")
        det_m = arr.compare(rdir, sd, "detail")
        enc = json.loads((sd / "encroachment_audit.json").read_text())
        grav = json.loads((sd / "gravity_audit.json").read_text()) if (sd / "gravity_audit.json").exists() else []
        ss_aud = json.loads((sd / "scale_support_audit.json").read_text()) if (sd / "scale_support_audit.json").exists() else []
        return script_path, code_txt, blend, sel_m, rev_m, det_m, enc, grav, ss_aud
    try:
        blend, sel_m, rev_m, det_m, enc, grav, ss_aud = build_and_eval(budget, rdir, stage_name, existing_files + [script_path], gpu)
    except Exception as exc:
        err_tail = (sd / "build.log").read_text(errors="ignore")[-1200:] if (sd / "build.log").exists() else str(exc)
        print(f"[{rdir.name}] {stage_name} build error, retrying once with traceback...", flush=True)
        fix_prompt = f"Your Python script failed in Blender. Fix ONLY the error and return the complete runnable Python script (NO markdown, NO imports).\nError:\n{err_tail}\n\nScript:\n{code_txt}"
        code_txt = author_code(budget, stage_name + "-fix", fix_prompt, boards[:1], max_usd=min(Decimal("0.26"), budget.remaining() - Decimal("0.02")), minimum_left=Decimal("0.02"), output_cap=max(output_cap, 9600), reasoning_effort="low")
        script_path.write_text(code_txt)
        blend, sel_m, rev_m, det_m, enc, grav, ss_aud = build_and_eval(budget, rdir, stage_name, existing_files + [script_path], gpu)
    return script_path, code_txt, blend, sel_m, rev_m, det_m, enc, grav, ss_aud

def run_scene(sid_or_dir, gpu):
    cand_dir = Path(sid_or_dir)
    if cand_dir.is_dir() and (cand_dir / "billing.json").exists():
        rdir = cand_dir.resolve()
        sid = json.loads((rdir / "billing.json").read_text()).get("scene", rdir.name)
    else:
        sid = str(sid_or_dir)
        rdir = RUN / sid
    budget = RoomBudget(rdir)
    # STRICTLY GT-3D-FREE: read ONLY observation-derived `obs_anchors.json` (never GT 3D `raw_arch_anchors.json`)
    obs_path = rdir / "obs_anchors.json"
    if not obs_path.is_file():
        raise FileNotFoundError(f"Missing observation-only {obs_path}; generate via prepare_equal_inputs.py (GT raw_arch_anchors.json is disabled)")
    arch = json.loads(obs_path.read_text())
    arch_only = [
        {k: a[k] for k in ("id", "label", "is_arch", "lo", "hi", "size", "obb", "srgb") if k in a}
        for a in arch["anchors"] if a.get("is_arch")
    ]
    fg_anchors = [
        {k: a[k] for k in ("id", "label", "is_arch", "lo", "hi", "size", "obb", "srgb") if k in a}
        for a in arch["anchors"] if not a.get("is_arch")
    ]
    zones_path = rdir / "zones.json"
    zones_cfg = json.loads(zones_path.read_text()) if zones_path.is_file() else None
    fg_clearance = json.loads((rdir / "fg_clearance.json").read_text())
    small_clearance = [[b["id"], b["label"], b["lo"], b["hi"]] for b in fg_clearance if b["volume"] < 0.35][:80]
    rev_cams = {c["frame"]: [round(x, 3) for row in c["c2w"] for x in row] for c in json.loads((rdir / "review.json").read_text())}
    det_cams = {c["frame"]: [round(x, 3) for row in c["c2w"] for x in row] for c in json.loads((rdir / "detail.json").read_text())}
    # Scale Stage A budget cleanly for larger rooms (e.g. $3.00 -> Stage A up to $0.55)
    lim_d = budget.limit
    stage_a_max = min(Decimal("0.60"), max(Decimal("0.26"), (lim_d * Decimal("0.22")).quantize(Decimal("0.01"))))
    stage_a_min_left = max(Decimal("0.65"), (lim_d * Decimal("0.68")).quantize(Decimal("0.01")))
    stage_a_cap = 7200 if zones_cfg else 5200

    # ============================================================
    # STAGE A: 100% FROM-SCRATCH ARCHITECTURAL SHELL + LIGHTS
    # ============================================================
    topdown_p = rdir / "stage-a-topdown-map.jpg"
    has_topdown = topdown_p.is_file()
    paged_a = sorted(rdir.glob("stage-a-photos-[0-9][0-9].jpg"))[:4]
    if not paged_a:
        paged_a = [rdir / "stage-a-photos-review.jpg", rdir / "stage-a-photos-detail.jpg"]
    stage_a_imgs = paged_a + ([topdown_p] if has_topdown else [])
    td_note_a = ", PLUS a GT-3D-free two-slice metric top-down (X,Y) floorplan map on a 0.5m coordinate grid (Gray=Walls, Blue=Tables/Furniture, Cyan=room_bounds, Green=kept in-house FG, Orange=tables/desks/cabinets for Astra, Yellow=NBV camera arrows — use this exact metric map + `obb` fields to align walls, cabinets, doors, windows, and furniture XY coordinates!)" if has_topdown else ""
    prompt_a = (
        f"STAGE A — Build the COMPLETE editable architectural shell FROM SCRATCH for room {sid} (starting from an EMPTY Blender scene + pure local in-house n032000_s020000 foreground meshes).\n"
        f"Images provided: {len(paged_a)} photo board(s) covering ALL {len(rev_cams) + len(det_cams)} scene-adaptive NBV calibrated photos ({len(rev_cams)} review + {len(det_cams)} detail){td_note_a}.\n\n"
        f"Build ONLY the architecture & lighting cleanly:\n"
        f"1. Exact floor, ceiling, ALL walls (respecting wall recesses/niches/alcoves, doorway openings, window openings — do NOT block any camera or seal an open recessed niche or doorway!), baseboards, trims, doors with frames & handles, window frames/mullions/glass, wall mirrors (use kind='mirror'), and ceiling light fixtures. STRICT BOUNDS RULE: keep ALL geometry within +0.30 m of `room_bounds`! NEVER build exterior courtyard/hallway backdrop walls 1–3 m outside windows (that blows up 3D Scene CD); if a window needs dark/warm backing, place a thin flush backing plane <= 0.15 m behind the glass.\n"
        f"2. CRITICAL FOREGROUND CLEARANCE RULE: Below is the list of pre-installed small/medium in-house foreground objects [id, label, lo, hi]. Keep ALL walls, partition returns, mirrors, and trims STRICTLY OUTSIDE these foreground object boxes (e.g., never extend a dividing partition wall into countertop toothbrushes, soap dispensers, sockets, switches, or niche bottles!).\n"
        f"3. Realistic procedural PBR materials matching the real DSLR photos closely (use kind='tile' with accurate tile_scale for tiled bathroom walls/floors; kind='vinyl' or 'plaster' or 'wood' as photographed; match exact photographed sRGB hues!).\n"
        f"4. Physical lights (AREA/POINT lights positioned at actual ceiling lamps, mirror sconces, or windows) + set_world(...) so brightness, warmth, and shadows match the DSLR photos naturally. Do NOT overexpose!\n"
        f"5. Do NOT hide or duplicate freestanding foreground objects yet (that is Stage B).\n\n"
        f"{API_CONTRACT}\n\n"
        f"Room overall bounds [lo, hi] (meters, +Z up, from shared training depth): {json.dumps(arch['room_bounds'])}\n"
        f"Observation-only architectural anchors from shared training masks+depth (id, label, lo, hi, size, srgb):\n{json.dumps(arch_only, separators=(',',':'))}\n"
        f"PRE-INSTALLED FOREGROUND CLEARANCE BOXES (DO NOT BURY THESE INSIDE WALLS/PARTITIONS!) [id, label, lo, hi]:\n{json.dumps(small_clearance, separators=(',',':'))}\n"
        f"Review cameras (c2w CV +Z fwd +Y down): {json.dumps(rev_cams, separators=(',',':'))}\n"
        f"Detail cameras: {json.dumps(det_cams, separators=(',',':'))}\n"
        f"Output ONLY complete runnable Python statements."
    )
    shell_path, shell_code, sa_blend, sa_sel, sa_rev, sa_det, sa_enc, sa_grav, sa_ss = safe_author_and_build(
        budget, rdir, "stage-a-shell", prompt_a,
        stage_a_imgs,
        [], "shell.py", gpu, max_usd=stage_a_max, min_left=stage_a_min_left, output_cap=stage_a_cap
    )
    print(f"[{sid}] STAGE A (from-scratch shell): select={sa_sel['selection_score']:.3f} (psnr={sa_sel['mean_psnr_db']:.2f}) | rev={sa_rev['mean_psnr_db']:.2f} | det={sa_det['mean_psnr_db']:.2f} | enc={len(sa_enc)} | grav={len(sa_grav)} | scale_sup={len(sa_ss)} | rem=${budget.remaining():.4f}", flush=True)

    best_blend = sa_blend
    best_sel = sa_sel["selection_score"]
    best_stage = "stage-a-shell"
    history = [dict(stage="stage-a-shell", accepted=True, select=sa_sel, review=sa_rev, detail=sa_det, encroachments=len(sa_enc), gravity_tilts=len(sa_grav), scale_support=len(sa_ss), rem=str(budget.remaining()))]

    fg_inv = json.loads((rdir / "fg_inventory.json").read_text())
    fg_ids = {int(r["id"]) for r in fg_inv}
    fg_compact = [[r["id"], r["tag"], r["label"], r["bounds"][0], r["bounds"][1], r["polys"]] for r in fg_inv]
    existing_shell_objs = sorted(set(re.findall(r"obj\(\s*['\"]([^'\"]+)['\"]", shell_code)))
    missing_fg_anchors = [a for a in fg_anchors if int(a["id"]) not in fg_ids]

    enc_block = (
        f"URGENT ENCROACHMENT / SEALED-SINK / OPEN-PLUMBING VIOLATIONS DETECTED (fix EVERY violation below! Call hide_astra(...) on the offending wall/cabinet/slab and rebuild it trimmed clear, with `open_top=True` under sinks, or leave open under-sink plumbing bays OPEN!):\n{json.dumps(sa_enc[:12], separators=(',',':'))}\n\n"
        if sa_enc else "Encroachment / sink-cavity / open-plumbing audit: 0 violations (clean clearance!).\n\n"
    )
    grav_block = (
        f"GRAVITY-TILT VIOLATIONS DETECTED (upright objects tilted >3.5 deg from +Z):\n{json.dumps(sa_grav[:12], separators=(',',':'))}\n\n"
        if sa_grav else ""
    )
    ss_block = (
        f"SCALE / FLOATING / TRUNCATION / BLOAT-CLUSTER VIOLATIONS DETECTED (sorted by severity — inspect carefully! If `BLOAT_OR_CLUSTER_REPLACE` or `TRUNCATED_REPLACE_OR_RESEED` or a mesh is visibly collapsed/merged/truncated — e.g. multiple bottles fused into a fat jug, or a transparent glass/PET bottle truncated to a floating label stub — call `hide_objects([id])` and rebuild each individual item cleanly with `lathe(...)` / primitives resting on its support; if only `FLOATING` on a healthy MARCO-registered foreground mesh, use ONLY tiny `adjust_object(id, offset=(0,0,-raycast_support_gap_m))` — NEVER anisotropically stretch healthy MARCO objects!):\n{json.dumps(sa_ss[:12], separators=(',',':'))}\n\n"
        if sa_ss else ""
    )
    plumbing_sink_anchors = [
        [a["id"], a["label"], a["lo"], a["hi"]]
        for a in arch["anchors"]
        if any(k in a["label"].lower() for k in ("sink", "basin", "pipe", "plumb", "dishwasher", "washing machine", "washer", "radiator"))
    ]
    sink_plumb_block = (
        f"CRITICAL SINK / PLUMBING / APPLIANCE-BAY ANCHORS [id, label, lo, hi] (NEVER seal recessed sinks with a solid counter/cabinet top, and NEVER enclose exposed `sink pipe`/under-sink bays or appliance bays with hallucinated base cabinets!):\n{json.dumps(plumbing_sink_anchors, separators=(',',':'))}\n\n"
        if plumbing_sink_anchors else ""
    )
    miss_block = (
        f"MANDATORY MISSING OBJECTS CHECKLIST (annotated objects NOT in installed foregrounds — inspect DSLR photos and build EVERY visible one at its exact [lo, hi] bounds, PLUS check photos for any UNANNOTATED visible items!):\n{json.dumps(missing_fg_anchors, separators=(',',':'))}\n\n"
        if missing_fg_anchors else ""
    )

    # ============================================================
    # STAGE B: LARGE OBJECTS, FIXTURES & CABINETRY (AUTO SUB-ZONE FOR LARGE SCENES >= 45 m^2!)
    # ============================================================
    crit_kinds_b = {"EXTERIOR_OUTLIER_MESH", "FIXTURE_MISSING_OR_HIDDEN", "EMPTY_SHELL_VOID", "FURNITURE_OVERLAP"}
    active_files = [shell_path]
    cur_folder = rdir / "stage-a-shell"
    cur_enc = sa_enc
    cur_ss = sa_ss
    supp_code_all = ""

    if zones_cfg and len(zones_cfg.get("zones", [])) >= 2:
        n_zones = len(zones_cfg["zones"])
        print(f"[{sid}] LARGE-SCENE SUB-ZONE STAGE B: {n_zones} zones ({zones_cfg['total_area_m2']} m^2, {zones_cfg['split_axis']}-axis)", flush=True)
        for zi, z in enumerate(zones_cfg["zones"]):
            z_name = z["name"]
            z_stage = f"stage-b-{z_name}"
            z_anc_set = set(z["anchor_ids"])
            z_fg_set = set(z["fg_ids"])
            z_missing = [a for a in fg_anchors if int(a["id"]) in z_anc_set and int(a["id"]) not in fg_ids]
            z_arch_anc = [a for a in arch_only if int(a["id"]) in z_anc_set]
            z_fg_comp = [r for r in fg_compact if int(r[0]) in z_fg_set]
            z_enc_rel = [e for e in cur_enc if int(e.get("fg_id", -1)) in z_fg_set or int(e.get("fg_id", -1)) < 0][:10]
            z_ss_rel = [s for s in cur_ss if int(s.get("id", -1)) in z_fg_set][:10]
            z_td = rdir / f"{z_name}_topdown.jpg"
            z_diff_boards = arr.zone_boards(rdir, cur_folder, ("review", "detail"), z["frames"], cur_folder / f"after_{z_name}", max_per_board=6)
            z_imgs = z_diff_boards[:2] + ([z_td] if z_td.is_file() else ([topdown_p] if has_topdown else []))

            zones_left = n_zones - zi - 1
            rem_now = budget.remaining()
            reserve_after = max(Decimal("0.30"), (lim_d * Decimal("0.22")).quantize(Decimal("0.01"))) + Decimal("0.20") * zones_left
            z_max_u = min(Decimal("0.48"), max(Decimal("0.22"), (rem_now - reserve_after + Decimal("0.20")) if rem_now > reserve_after else Decimal("0.22")))
            z_min_l = min(reserve_after, max(Decimal("0.18"), rem_now - z_max_u))
            prev_objs_now = sorted(set(re.findall(r"obj\(\s*['\"]([^'\"]+)['\"]", shell_code + "\n" + supp_code_all)))

            prompt_bz = (
                f"STAGE B ({z_name.upper()} — Zone {zi+1}/{n_zones} of large room {sid}, bounds={z['bounds']}, overlap={z['bounds_with_overlap']}).\n"
                f"Images provided: {len(z_diff_boards[:2])} rendered diff board(s) for THIS ZONE's cameras (DSLR | Current Render | Zoomed Worst-Error Crops) + THIS ZONE's high-res metric top-down map (`{z_name}_topdown.jpg`).\n"
                f"Current global score: select={best_sel:.3f}.\n\n"
                f"FOCUS STRICTLY ON THIS ZONE ({z['bounds']}) — DO NOT rebuild other zones or unchanged outer shell walls!\n"
                f"Build ALL missing large furniture, workstations, lab benches, tables, desks, cabinets, server racks, gantries, floor mats, partitions, and missing props inside {z['bounds']}:\n"
                f"1. PRESERVE HEALTHY IN-HOUSE `n032000_s020000` FOREGROUNDS in this zone (listed below)! NEVER spawn a duplicate Astra chair/robot/equipment on top of an installed in-house foreground (triggers `FURNITURE_OVERLAP`).\n"
                f"2. Use the high-res local top-down map (`0.5 m` grid, Gray=Walls, Blue=Tables, Green=Kept FG, Orange=Missing Astra anchors) + exact `[lo, hi, obb]` coordinates below so EVERY desk, cabinet, workbench, gantry, and mat aligns to within centimeters.\n"
                f"3. Fix any zone encroachments / scale-support issues below.\n\n"
                f"Zone encroachments: {json.dumps(z_enc_rel, separators=(',',':'))}\n"
                f"Zone scale/support flags: {json.dumps(z_ss_rel, separators=(',',':'))}\n"
                f"Zone missing furniture/equipment anchors [id, label, lo, hi, obb]:\n{json.dumps(z_missing, separators=(',',':'))}\n"
                f"Zone architectural/cabinet anchors:\n{json.dumps(z_arch_anc, separators=(',',':'))}\n"
                f"Installed in-house foregrounds in this zone [id, tag, label, lo, hi, polys]:\n{json.dumps(z_fg_comp, separators=(',',':'))}\n\n"
                f"{API_CONTRACT}\n\n"
                f"Existing Astra object names (for hide_astra if needed): {json.dumps(prev_objs_now[-80:])}\n"
                f"Output ONLY complete runnable incremental Python statements for {z_name}."
            )
            zp, zcode, zb, zsel, zrev, zdet, zenc, zgrav, zss = safe_author_and_build(
                budget, rdir, z_stage, prompt_bz,
                z_imgs, active_files, f"{z_name}.py", gpu,
                max_usd=z_max_u, min_left=z_min_l, output_cap=6000
            )
            cur_crit_z = sum(1 for e in cur_enc if e.get("kind") in crit_kinds_b)
            z_crit = sum(1 for e in zenc if e.get("kind") in crit_kinds_b)
            z_audit_imp = (z_crit < cur_crit_z) or (len(cur_enc) > 0 and len(zenc) < len(cur_enc)) or (len(cur_ss) > 0 and len(zss) < len(cur_ss))
            z_acc = (z_crit <= cur_crit_z + 1) and (
                (zsel["selection_score"] > best_sel - 0.10)
                or (z_audit_imp and zsel["selection_score"] >= best_sel - 0.25)
                or (zrev["mean_psnr_db"] + zdet["mean_psnr_db"] > (sa_rev["mean_psnr_db"] + sa_det["mean_psnr_db"]) - 0.15)
            )
            if z_acc:
                active_files = active_files + [zp]
                cur_folder = rdir / z_stage
                cur_enc = zenc
                cur_ss = zss
                supp_code_all += "\n" + zcode
                if zsel["selection_score"] >= best_sel - 0.02:
                    best_blend = zb; best_sel = max(best_sel, zsel["selection_score"]); best_stage = z_stage
            history.append(dict(stage=z_stage, accepted=z_acc, select=zsel, review=zrev, detail=zdet, encroachments=len(zenc), scale_support=len(zss), rem=str(budget.remaining())))
            print(f"[{sid}] STAGE B ({z_name}): select={zsel['selection_score']:.3f} (psnr={zsel['mean_psnr_db']:.2f}, accepted={z_acc}) | rev={zrev['mean_psnr_db']:.2f} | det={zdet['mean_psnr_db']:.2f} | enc={len(zenc)} | scale_sup={len(zss)} | rem=${budget.remaining():.4f}", flush=True)
        supp_code = supp_code_all
    else:
        arch_prompt_b = missing_fg_anchors[:65]
        prompt_b = (
            f"STAGE B — Foreground Audit, Encroachment/Scale/Support Fix, Gravity-Aligned Cabinetry & Missing Fixtures for from-scratch room {sid}.\n"
            f"Images provided: (1) Stage A result on review views (DSLR | Current Blender Render | Zoomed Worst-Error Crops), (2) Stage A result on detail views.\n"
            f"Stage A metrics: select={sa_sel['selection_score']:.3f} (mean PSNR {sa_sel['mean_psnr_db']:.2f} dB), review={sa_rev['mean_psnr_db']:.2f} dB, detail={sa_det['mean_psnr_db']:.2f} dB.\n\n"
            f"{enc_block}{grav_block}{ss_block}{sink_plumb_block}{miss_block}"
            f"Carefully inspect EVERY DSLR photo vs the Stage A render (which has your fresh shell + pure local in-house fill_ten foreground meshes):\n"
            f"1. PRESERVE HEALTHY IN-HOUSE SMALL OBJECTS & MARCO POSES! Keep crisp, well-posed in-house small foregrounds intact. NEVER anisotropically stretch MARCO foregrounds with `adjust_object(..., scale=...)` (keep scale ~1.0, use only minor Z floor-snap if floating). HOWEVER, actively `hide_objects([id])` + rebuild parametrically whenever a mesh is visibly: (a) truncated/holey/broken, (b) a MERGED MULTI-OBJECT CLUSTER collapsed into chunky blobs, or (c) a TRANSPARENT glass/PET bottle/jar truncated to only its opaque label stub.\n"
            f"2. EVIDENCE-ONLY CABINETRY (`cabinet(...)`) + OPEN-SINK / OPEN-BAY RULE: Build `cabinet(...)` ONLY where actual cabinet doors/carcasses are visibly photographed OR explicitly anchored as a cabinet! NEVER hallucinate an extra base cabinet beneath a sink where the under-sink space is open, has exposed `sink pipe`/plumbing, or houses an under-counter appliance (washing machine/dishwasher) — leave open bays genuinely OPEN! Whenever a sink bowl drops into a countertop or sink base cabinet, ALWAYS cut the countertop with 4 perimeter strips around the bowl opening AND pass `open_top=True, shelves=0` to any sink base `cabinet(...)` so the recessed stainless/ceramic basin is NEVER sealed flat!\n"
            f"3. COMPLETE MISSING & CLUSTERED SMALL ITEMS WITH FINE DETAIL: Build EVERY visible item from MANDATORY MISSING OBJECTS CHECKLIST above AND any unannotated small item visible in the DSLR photos (ALWAYS trust DSLR photos over noisy category labels — e.g. if an anchor is visibly a bottle crate or a cluster of standing bottles, build every individual bottle!). For standing bottles/glasses/jars on tables, counters, or trolleys, model EACH visible bottle individually with `lathe(...)` (slender cylindrical body, curved shoulder, narrow neck, distinct colored cap, cylindrical paper wrap label, and `glass` material: dark amber/olive for beer bottles, clear translucent `alpha=0.35, rough=0.06` for clear PET water bottles and glass bowls), resting directly on the tabletop!\n"
            f"4. TEXT/LABELS RULE: Always use world-space `stencil_text(name, text, center, normal, height, mat, up=...)` with outward `normal`.\n"
            f"5. Fine-tune overall exposure/lighting if Stage A is too bright, too dark, or wrong color temperature.\n"
            f"Note: Stage A's shell.py ALREADY runs before your Stage B script — do NOT rebuild clean walls/floor/ceiling unless fixing an encroachment!\n\n"
            f"{API_CONTRACT}\n\n"
            f"Existing Stage A Astra object names: {json.dumps(existing_shell_objs)}\n"
            f"Installed pure in-house foreground meshes [id, tag, label, lo, hi, polys]:\n{json.dumps(fg_compact, separators=(',',':'))}\n"
            f"Output ONLY complete runnable Python statements."
        )
        sa_rev_boards = sorted((rdir / "stage-a-shell").glob("after_review_p*.jpg")) or [rdir / "stage-a-shell/after_review.jpg"]
        sa_det_boards = sorted((rdir / "stage-a-shell").glob("after_detail_p*.jpg")) or [rdir / "stage-a-shell/after_detail.jpg"]
        sa_worst = rdir / "stage-a-shell/worst_views.jpg"
        stage_b_imgs = (sa_rev_boards[:2] + sa_det_boards[:1] + ([sa_worst] if sa_worst.is_file() and len(sa_rev_boards) + len(sa_det_boards) > 3 else sa_det_boards[1:2]))[:4] + ([topdown_p] if has_topdown else [])
        supp_path, supp_code, sb_blend, sb_sel, sb_rev, sb_det, sb_enc, sb_grav, sb_ss = safe_author_and_build(
            budget, rdir, "stage-b-large", prompt_b,
            stage_b_imgs,
            [shell_path], "supplement.py", gpu, max_usd=min(Decimal("0.32"), budget.remaining() - Decimal("0.22")), min_left=Decimal("0.22"), output_cap=5600
        )
        sa_crit = sum(1 for e in sa_enc if e.get("kind") in crit_kinds_b)
        sb_crit = sum(1 for e in sb_enc if e.get("kind") in crit_kinds_b)
        sb_audit_imp = (sb_crit < sa_crit) or (len(sa_enc) > 0 and len(sb_enc) < len(sa_enc)) or (len(sa_ss) > 0 and len(sb_ss) < len(sa_ss))
        sb_acc = (sb_crit <= sa_crit) and (
            (sb_sel["selection_score"] > best_sel + 0.002)
            or (sb_audit_imp and sb_sel["selection_score"] >= best_sel - 0.20)
        )
        if sb_acc:
            best_blend = sb_blend; best_sel = sb_sel["selection_score"]; best_stage = "stage-b-large"
        history.append(dict(stage="stage-b-large", accepted=sb_acc, select=sb_sel, review=sb_rev, detail=sb_det, encroachments=len(sb_enc), scale_support=len(sb_ss), rem=str(budget.remaining())))
        print(f"[{sid}] STAGE B (large objects & fixtures): select={sb_sel['selection_score']:.3f} (psnr={sb_sel['mean_psnr_db']:.2f}, accepted={sb_acc}) | rev={sb_rev['mean_psnr_db']:.2f} | det={sb_det['mean_psnr_db']:.2f} | enc={len(sb_enc)} | scale_sup={len(sb_ss)} | rem=${budget.remaining():.4f}", flush=True)
        active_files = [shell_path, supp_path] if sb_acc or (sb_rev["mean_psnr_db"] + sb_det["mean_psnr_db"] >= sa_rev["mean_psnr_db"] + sa_det["mean_psnr_db"]) else [shell_path]
        cur_folder = rdir / ("stage-b-large" if len(active_files) == 2 else "stage-a-shell")
        cur_enc = sb_enc if len(active_files) == 2 else sa_enc
        cur_ss = sb_ss if len(active_files) == 2 else sa_ss

    # ============================================================
    # STAGE C (Rounds 1..4): DECOUPLED COMPLETENESS + INCREMENTAL VISUAL REPAIR
    # Round 1 prioritizes clearing remaining scale/support/missing small-object defects (without touching global lights);
    # Rounds 2..4 polish materials, lighting, exposure, and remaining visual gaps!
    # ============================================================
    existing_mats = sorted(set(re.findall(r"mat\(\s*['\"]([^'\"]+)['\"]", shell_code + "\n" + supp_code)))
    existing_objs = sorted(set(re.findall(r"obj\(\s*['\"]([^'\"]+)['\"]", shell_code + "\n" + supp_code)))

    stage_c_cap_usd = min(Decimal("0.48"), max(Decimal("0.22"), (lim_d * Decimal("0.16")).quantize(Decimal("0.01"))))
    stage_c_out_cap = 3800 if zones_cfg else 2800
    def _anc_vol(a):
        lo, hi = a["lo"], a["hi"]
        return max(0.01, hi[0] - lo[0]) * max(0.01, hi[1] - lo[1]) * max(0.01, hi[2] - lo[2])
    missing_c_sorted = sorted(missing_fg_anchors, key=lambda a: -_anc_vol(a))[:48]
    fg_c_summary = [[r[0], r[2], r[3], r[4]] for r in fg_compact] if len(fg_compact) > 40 else fg_compact

    for r_idx in (1, 2, 3, 4):
        rem = budget.remaining()
        sname = f"stage-c{r_idx}-repair"
        existing_c_script = rdir / sname / f"repair_c{r_idx}.py"
        if rem < Decimal("0.12") and not (existing_c_script.exists() and existing_c_script.stat().st_size > 40):
            break
        max_u = min(stage_c_cap_usd, rem - Decimal("0.01"))
        min_l = Decimal("0.01") if r_idx == 4 or rem < Decimal("0.26") else Decimal("0.08")
        enc_c = (
            f"REMAINING ENCROACHMENT / SEALED-SINK / OPEN-PLUMBING VIOLATIONS (FIX IMMEDIATELY with hide_astra + open_top=True or trimmed rebuild!): {json.dumps(cur_enc[:10], separators=(',',':'))}\n"
            if cur_enc else "Encroachment / sink-cavity / open-plumbing audit: 0 violations.\n"
        )
        ss_c = (
            f"REMAINING SCALE / FLOATING / TRUNCATION / BLOAT-CLUSTER VIOLATIONS (use tiny Z floor-snap ONLY on healthy meshes, or `hide_objects([id])` + rebuild cleanly if `BLOAT_OR_CLUSTER_REPLACE`, `TRUNCATED_REPLACE_OR_RESEED`, merged bottle cluster, or truncated transparent bottle stub — NEVER stretch healthy MARCO objects!): {json.dumps(cur_ss[:12], separators=(',',':'))}\n"
            if cur_ss else "Scale/support audit: 0 violations.\n"
        )
        completeness_focus = (
            "ROUND 1 SPECIAL FOCUS — SMALL-OBJECT COMPLETENESS, TABLETOP/TROLLEY BOTTLES, SINK CAVITY & SUPPORT PASS:\n"
            "Before touching global lighting, fix ALL remaining encroachment/sealed-sink/open-plumbing/floating/truncation violations listed above (check that EVERY recessed sink bowl is visibly concave/open, NOT sealed flat by a cabinet top or counter slab, and under-sink plumbing/appliance bays are genuinely open!) AND perform a zone-by-zone DSLR-vs-Render census: replace any collapsed bottle clusters or truncated transparent bottle stubs with individual detailed `lathe(...)` bottles (with necks, caps, labels, and translucent glass) and NEVER replace a visually verified bottle crate with a solid bin just because of a noisy label!\n"
            if r_idx == 1 else ""
        )
        prompt_c = (
            f"STAGE C Incremental Visual Repair Round {r_idx} for from-scratch room {sid} (remaining API budget ${rem:.3f}).\n"
            f"Images provided: (1) Dynamic TOP-6 WORST-PSNR views across ALL {len(rev_cams) + len(det_cams)} adaptive room views (DSLR | Current Render | Zoomed Worst-Error Crops — FIX THESE BLIND SPOTS FIRST!), (2) Rotating coverage board" + (", (3) GT-3D-free Metric Top-Down Floorplan Map" if (r_idx == 1 and has_topdown) else "") + ".\n"
            f"Metrics history: " + ", ".join(f"{h['stage']}: sel={h['select']['selection_score']:.3f} (psnr={h['select']['mean_psnr_db']:.2f}, rev={h['review']['mean_psnr_db']:.2f}, det={h['detail']['mean_psnr_db']:.2f})" for h in history) + "\n"
            f"{enc_c}{ss_c}{completeness_focus}\n"
            f"IMPORTANT: Your script runs INCREMENTALLY right AFTER previous accepted scripts — DO NOT reprint unchanged walls or objects! Keep your script CONCISE (<120 lines):\n"
            f"1. Clear any remaining scale/floating/truncation/encroachment/furniture-overlap/exterior-outlier/missing-fixture violations and add any missing objects visible in DSLR photos. STRICT RULES: (a) NEVER build exterior backdrop walls > 0.35 m outside `room_bounds`, (b) NEVER call `hide_astra(...)` on a sink, counter, workbench, cabinet, toilet, or primary fixture without rebuilding it in the exact same script, and (c) NEVER spawn a duplicate chair/desk on top of an earlier Astra or kept in-house chair without calling `hide_astra(...)` first!\n"
            f"2. Fix material albedo/warmth/roughness mismatches using edit_material(name_substr, color='#RRGGBB', rough=..., color_gain=...).\n"
            f"3. Fix lighting warmth, exposure, and shadow contrast using scale_existing_lights(...), set_exposure(...), set_world(...).\n"
            f"4. Never hide healthy upright in-house small objects unless replacing a verified truncated/holey mesh.\n\n"
            f"{API_CONTRACT}\n\n"
            f"Existing Astra material keys: {json.dumps(existing_mats[-60:])}\n"
            f"Existing Astra object names: {json.dumps(existing_objs[-90:])}\n"
            f"Missing annotated items [id, label, lo, hi, obb]: {json.dumps([[a['id'], a['label'], a['lo'], a['hi'], a.get('obb')] for a in missing_c_sorted], separators=(',',':'))}\n"
            f"Pure in-house foregrounds: {json.dumps(fg_c_summary, separators=(',',':'))}\n"
            f"Return ONLY a concise, complete runnable incremental Python patch script (NO markdown, NO imports)."
        )
        all_cov_boards = sorted(cur_folder.glob("after_review_p*.jpg")) + sorted(cur_folder.glob("after_detail_p*.jpg"))
        if not all_cov_boards:
            all_cov_boards = [cur_folder / "after_review.jpg", cur_folder / "after_detail.jpg"]
        rot_board = all_cov_boards[(r_idx - 1) % len(all_cov_boards)]
        c_imgs = ([cur_folder / "worst_views.jpg"] if (cur_folder / "worst_views.jpg").is_file() else []) + [rot_board] + ([topdown_p] if (r_idx == 1 and has_topdown) else [])
        try:
            c_path, c_code, c_blend, c_sel, c_rev, c_det, c_enc, c_grav, c_ss = safe_author_and_build(
                budget, rdir, sname, prompt_c,
                c_imgs,
                active_files, f"repair_c{r_idx}.py", gpu, max_usd=max_u, min_left=min_l, output_cap=stage_c_out_cap
            )
        except ValueError as exc:
            if "Insufficient budget" in str(exc):
                print(f"[{sid}] {sname}: stopping Stage C cleanly due to budget guard ({exc})", flush=True)
                break
            raise
        crit_kinds = {"EXTERIOR_OUTLIER_MESH", "FIXTURE_MISSING_OR_HIDDEN", "EMPTY_SHELL_VOID", "FURNITURE_OVERLAP"}
        cur_crit = sum(1 for e in cur_enc if e.get("kind") in crit_kinds)
        c_crit = sum(1 for e in c_enc if e.get("kind") in crit_kinds)
        crit_regressed = c_crit > cur_crit
        audit_improved = (c_crit < cur_crit) or (len(c_ss) < len(cur_ss)) or (len(c_enc) < len(cur_enc))
        c_acc = (not crit_regressed) and (
            (c_sel["selection_score"] > best_sel + 0.002)
            or (audit_improved and c_sel["selection_score"] >= best_sel - 0.05)
        )
        if crit_regressed:
            print(f"[{sid}] {sname}: REJECTED due to critical audit regression (EXTERIOR_OUTLIER_MESH / FIXTURE_MISSING_OR_HIDDEN: {cur_crit} -> {c_crit})", flush=True)
        if c_acc:
            best_blend = c_blend; best_sel = max(best_sel, c_sel["selection_score"]); best_stage = sname
            active_files = active_files + [c_path]
            cur_folder = rdir / sname
            cur_enc = c_enc
            cur_ss = c_ss
            existing_mats = sorted(set(existing_mats + re.findall(r"mat\(\s*['\"]([^'\"]+)['\"]", c_code)))
            existing_objs = sorted(set(existing_objs + re.findall(r"obj\(\s*['\"]([^'\"]+)['\"]", c_code)))
        history.append(dict(stage=sname, accepted=c_acc, select=c_sel, review=c_rev, detail=c_det, encroachments=len(c_enc), scale_support=len(c_ss), rem=str(budget.remaining())))
        print(f"[{sid}] {sname}: select={c_sel['selection_score']:.3f} (psnr={c_sel['mean_psnr_db']:.2f}, accepted={c_acc}) | rev={c_rev['mean_psnr_db']:.2f} | det={c_det['mean_psnr_db']:.2f} | enc={len(c_enc)} | scale_sup={len(c_ss)} | rem=${budget.remaining():.4f}", flush=True)

    # ============================================================
    # STAGE D (LOCAL $0 API): THREE-STEP DELIGHTING COLOR PROJECTION & SURFACE CALIBRATION
    # Runs automatically whenever calibrated training masks & projections (`obs_dir/projection/`) exist.
    # ============================================================
    colorproj_summary = None
    relight_pure_blend = None
    billing_cfg = json.loads((rdir / "billing.json").read_text())
    obs_candidates = []
    if billing_cfg.get("obs_dir"):
        obs_candidates.append(Path(billing_cfg["obs_dir"]))
    obs_candidates.append(rdir)
    obs_candidates.extend(sorted((REPO / "outputs").glob(f"scannetpp_hybrid_rerun_*/{sid}"), reverse=True))
    obs_dir = next((p for p in obs_candidates if (p / "projection").is_dir()), None)
    if obs_dir is not None and (SK / "project_colors.py").exists() and billing_cfg.get("colorproj_mode") != "skip_in_rfs":
        cp_out = rdir / "stage-d-colorproj"
        cp_out.mkdir(parents=True, exist_ok=True)
        cp_mode = billing_cfg.get("colorproj_mode", "full")
        print(f"[{sid}] STAGE D (local $0 API color projection, mode={cp_mode}, obs={obs_dir})...", flush=True)
        env_cp = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu))
        cp_cmd = [
            sys.executable, SK / "project_colors.py",
            "--room-dir", rdir, "--blend", best_blend, "--obs-dir", obs_dir,
            "--out-dir", cp_out, "--gpu", str(gpu), "--mode", cp_mode,
        ]
        if billing_cfg.get("raw_data_root"):
            cp_cmd.extend(["--raw-dir", billing_cfg["raw_data_root"]])
        budget.command(
            "stage-d-colorproj",
            cp_cmd,
            gpu=True, seconds=2700, log=cp_out / "pipeline.log", env=env_cp
        )
        if (cp_out / "colorproj_summary.json").exists():
            colorproj_summary = json.loads((cp_out / "colorproj_summary.json").read_text())
            cp_win = colorproj_summary["winner_variant"]
            cp_sel = colorproj_summary["select_scores"][cp_win]
            relight_pure_blend = colorproj_summary.get("relight_pure_blend")
            cp_acc = cp_sel["selection_score"] > best_sel + 0.005
            if cp_acc:
                best_blend = Path(colorproj_summary["final_blend"])
                best_sel = cp_sel["selection_score"]
                best_stage = f"stage-d-colorproj ({cp_win})"
            history.append(dict(stage="stage-d-colorproj", variant=cp_win, accepted=cp_acc, select=cp_sel, api_cost_usd=0.0, rem=str(budget.remaining())))
            print(f"[{sid}] STAGE D ({cp_win}): select={cp_sel['selection_score']:.3f} (psnr={cp_sel['mean_psnr_db']:.2f}, accepted={cp_acc}, $0 API)", flush=True)

    # ============================================================
    # FINAL OFFICIAL EVALUATION & COST REPORT
    # ============================================================
    final_dir = rdir / "final"
    render_splits(budget, best_blend, rdir, final_dir, ("official", "select"), gpu, "final")
    final_off = arr.compare(rdir, final_dir, "official")
    final_sel = arr.compare(rdir, final_dir, "select")
    cost_rep = rcr.report(rdir)
    summary = {
        "scene": sid,
        "from_scratch": True,
        "prior_shell_reused": False,
        "bugfixes_v2": [
            "npz_world_direct_loader_no_gltf_double_rotation",
            "glb_vertex_color_and_uv_preservation",
            "automated_shell_vs_foreground_encroachment_audit",
            "right_handed_non_mirrored_stencil_text",
            "three_stage_delighting_color_projection_and_surface_calibration",
        ],
        "winner_stage": best_stage,
        "final_blend": str(best_blend),
        "relight_pure_blend": relight_pure_blend,
        "colorproj": colorproj_summary,
        "final_select": final_sel,
        "final_official": final_off,
        "stages": history,
        "cost": {k: cost_rep[k] for k in ("limit_usd", "api_receipts_usd", "remaining_api_usd", "within_operational_allowance", "local_compute_separate")},
    }
    write(rdir / "final-summary.json", summary)
    write(rdir / "cost-report.json", cost_rep)
    print(f"\n=== [{sid}] 100% FROM-SCRATCH (FIXED v2) COMPLETE ===\n  Winner: {best_stage}\n  Total API (from zero): ${cost_rep['api_receipts_usd']} / ${cost_rep['limit_usd']} (rem=${cost_rep['remaining_api_usd']})\n  Select PSNR: {final_sel['mean_psnr_db']:.2f} dB (score {final_sel['selection_score']:.3f})\n  Official PSNR: {final_off['mean_psnr_db']:.2f} dB (score {final_off['selection_score']:.3f})", flush=True)

if __name__ == "__main__":
    run_scene(sys.argv[1], sys.argv[2])
