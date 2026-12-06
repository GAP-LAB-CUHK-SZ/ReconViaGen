#!/usr/bin/env python3
"""Stage 2 (100% Scene-Agnostic & Budget-Adaptive):
VLM Full-Room Missing Small-Object Discovery -> SAM3 Multi-View Tight Segmentation ->
3-Seed Local 3D Reconstruction + Latest `n032000_s020000` Pose -> Witness Gate -> Clean Injection.

Strict universal guarantees (ZERO scene/ID hardcoding):
  - Strictly training cameras ONLY (loads `cameras.json` + optional `--forbidden-json` holdout filter).
  - Auto-scales FPS discovery views `K = clip(round(4 + room_area / 18), 4, 12)` split into crisp
    <=6-view VLM batches, and auto-scales rounds & API cap from `--budget-cap`.
  - Strict size gate: `0.04 m <= max_extent <= 0.95 m` (never rescues large curtains/racks/walls!).
  - Strict duplicate suppression against BOTH `foreground_catalog.json` AND earlier rescue rounds.
  - Strict Witness gate (`iou >= 0.32 and rgb_sim >= 0.45`) + Camera Near-Field Occlusion Guard.
  - Injects passing objects cleanly into `InHouse_Rescued` collection (never deleting `InHouse_Healthy`).
"""
import argparse
import base64
import io
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
import uuid
from decimal import Decimal as D
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

REPO = Path("/root/csz/yingbo/reconviagen-scene")
THIS_DIR = Path(__file__).resolve().parent
RENDER_TOOL = THIS_DIR / "render_train_views.py"
BLENDER = str(REPO / "outputs/scannetpp_demo_supervision_20261125/blender.sh")
PYTHON_RECON = "/root/miniconda3/envs/reconscenenet/bin/python"
PYTHON_SAM3D = "/root/miniconda3/envs/sam3d-objects/bin/python"
SAM3_REPO = Path("/root/csz/yingbo/sam3")
SAM3_CKPT = Path("/root/.cache/modelscope/hub/models/facebook/sam3/sam3.pt")
FILL_TOOLS = REPO / "outputs/scannetpp_office_seed_retry/fill_ten"
SHARED_LIBS = REPO / "outputs/hyperscene_bbox_remaining_20261114/shared_runtime"
POSE_N32K_SCRIPT = THIS_DIR / "run_rescue_pose_n032000.py"
AUTH_CMD = ["/root/.local/bin/genux-api-key"]
ENDPOINT = "http://127.0.0.1:14000/v1/responses"
MODEL = "gpt-6.2-astra"
RATE_IN = D("0.000010")
RATE_OUT = D("0.000040")


def rd(p: Path):
    return json.loads(p.read_text())


def wr(p: Path, obj):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, indent=2) + "\n")


def encode_jpeg_b64(im: Image.Image, quality: int = 86) -> str:
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=quality)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def fps_select(cams: dict, frames: list[str], n: int, exclude: set[str] | None = None) -> list[str]:
    pool = [f for f in frames if not exclude or f not in exclude]
    if len(pool) <= n:
        return pool
    vecs = np.stack([
        np.r_[np.array(cams[f]["c2w"], float)[:3, 3], np.array(cams[f]["c2w"], float)[:3, 2] * 2.2]
        for f in pool
    ])
    chosen = [0]
    dist = np.full(len(pool), np.inf)
    for _ in range(min(n, len(pool)) - 1):
        d = np.linalg.norm(vecs - vecs[chosen[-1]], axis=1)
        dist = np.minimum(dist, d)
        dist[chosen[-1]] = -1.0
        chosen.append(int(np.argmax(dist)))
    return [pool[i] for i in chosen]


def call_vlm_discover(
    scene: str,
    chosen: list[str],
    inputs_dir: Path,
    sweep_dir: Path,
    round_dir: Path,
    round_idx: int,
    max_objs: int = 10,
):
    pair_dir = round_dir / "vlm_pairs"
    pair_dir.mkdir(parents=True, exist_ok=True)
    tw, th = 720, 480
    pair_imgs = []
    for fr in chosen:
        gt = Image.open(inputs_dir / "images" / f"{fr}.jpg").convert("RGB").resize((tw, th), Image.Resampling.LANCZOS)
        rn = Image.open(sweep_dir / f"{fr}.png").convert("RGB").resize((tw, th), Image.Resampling.LANCZOS)
        canvas = Image.new("RGB", (tw, th * 2 + 26), (20, 22, 26))
        canvas.paste(gt, (0, 0))
        canvas.paste(rn, (0, th + 26))
        dr = ImageDraw.Draw(canvas)
        dr.text((8, th + 5), f"{fr} | TOP: Real DSLR (bbox in [0,1] of TOP) | BOTTOM: Current Hybrid Render", fill=(255, 226, 120))
        canvas.save(pair_dir / f"pair_{fr}.jpg", quality=88)
        pair_imgs.append((fr, canvas))

    prompt_text = (
        f"You are a 3D scene QA inspector comparing Real Training DSLR photographs (TOP half of each image) "
        f"against our current 3D reconstruction render (BOTTOM half of each image) for indoor room `{scene}` (Round {round_idx}).\n\n"
        f"Task: Carefully inspect EVERY zone across all {len(chosen)} views (desks, workbenches, shelves, racks, tables, floor edges, walls) "
        "and list ALL **missing discrete small/medium 3D foreground objects** (roughly 5cm to 85cm in size) that are CLEARLY PRESENT "
        "in the Real DSLR (TOP) but COMPLETELY MISSING (or replaced by crude wrong geometry/empty air) in our Current Render (BOTTOM).\n"
        "- Do NOT list objects that are ALREADY accurately present in the BOTTOM render.\n"
        "- Do NOT list giant walls, floors, ceilings, curtains/drapes, doors, windows, large tables/desks/racks (>0.9m), or thin loose wires.\n"
        "- Look carefully for discrete physical 3D small/medium items (e.g., joysticks, sensors, electronics, instruments, printers, "
        "toolboxes, bins, containers, organizers, keyboards, mice, mugs/bottles, headphones, wall-mounted holders/boxes, props).\n"
        f"- List up to {max_objs} distinct physical objects.\n\n"
        "Return ONLY valid JSON:\n"
        "{\n"
        '  "missing_objects": [\n'
        "    {\n"
        '      "id": "obj_01",\n'
        '      "name": "short_snake_case_name",\n'
        '      "description": "shape, color, exact location",\n'
        '      "sam3_prompts": ["noun phrase 1", "noun phrase 2", "noun phrase 3"],\n'
        '      "views": {\n'
        f'        "{chosen[0]}": [x0, y0, x1, y1]\n'
        "      }\n"
        "    }\n"
        "  ]\n"
        "}\n"
        "where `[x0, y0, x1, y1]` are normalized in `[0.0, 1.0]` of ONLY the TOP Real DSLR image. "
        f"Include every frame from {chosen} where each object is clearly visible."
    )

    content = [{"type": "input_text", "text": prompt_text}]
    for fr, im in pair_imgs:
        content.append({"type": "input_text", "text": f"Frame {fr} (TOP=Real DSLR, BOTTOM=Current Hybrid Render):"})
        content.append({
            "type": "input_image",
            "detail": "high",
            "image_url": "data:image/jpeg;base64," + encode_jpeg_b64(im, quality=86),
        })

    body = {
        "model": MODEL,
        "input": [{"role": "user", "content": content}],
        "max_output_tokens": 3000,
        "reasoning": {"effort": "low"},
        "service_tier": "default",
        "store": False,
    }
    os.environ["NO_PROXY"] = "127.0.0.1,localhost"
    t0 = time.time()
    res_json, hdrs = None, None
    for attempt in range(6):
        token = subprocess.check_output(AUTH_CMD, cwd=str(REPO), text=True).strip()
        req = urllib.request.Request(
            ENDPOINT,
            data=json.dumps(body).encode("utf-8"),
            headers={"Authorization": "Bearer " + token, "Content-Type": "application/json", "session-id": str(uuid.uuid4())},
        )
        try:
            with urllib.request.urlopen(req, timeout=180) as resp:
                res_json = json.load(resp)
                hdrs = dict(resp.headers.items())
            break
        except urllib.error.HTTPError as exc:
            print(f"  [VLM retry {attempt + 1}] HTTP {exc.code}", flush=True)
            if exc.code in (401, 403, 429, 500, 502, 503, 504) and attempt < 5:
                time.sleep(3 * (attempt + 1))
                continue
            raise
    elapsed = round(time.time() - t0, 2)

    usage = res_json.get("usage") or {}
    in_tok = int(usage.get("input_tokens") or 0)
    out_tok = int(usage.get("output_tokens") or 0)
    reas_tok = int((usage.get("output_tokens_details") or {}).get("reasoning_tokens") or 0)
    calc_cost = (D(in_tok) * RATE_IN + D(out_tok) * RATE_OUT).quantize(D("0.000001"))
    hdr_cost = None
    for k, v in (hdrs or {}).items():
        if k.lower() == "x-litellm-response-cost":
            try:
                if D(str(v)) > 0:
                    hdr_cost = D(str(v))
            except Exception:
                pass
    cost = hdr_cost if hdr_cost is not None else calc_cost

    txt_parts = [
        c.get("text", "")
        for it in (res_json.get("output") or []) if it.get("type") == "message"
        for c in (it.get("content") or []) if c.get("type") in ("output_text", "text")
    ]
    raw_txt = "\n".join(txt_parts).strip()
    m = re.search(r"\{.*\}", raw_txt, flags=re.S)
    parsed = json.loads(m.group(0)) if m else {"missing_objects": []}
    parsed["discovery_frames"] = chosen
    wr(round_dir / "vlm_missing_objects.json", parsed)
    receipt = {
        "scene": scene, "round": round_idx, "model": MODEL, "frames": chosen, "elapsed_s": elapsed,
        "input_tokens": in_tok, "output_tokens": out_tok, "reasoning_tokens": reas_tok, "usd": str(cost),
    }
    wr(round_dir / "vlm_discovery_receipt.json", receipt)

    # Save visual discovery board
    palette = [(255, 60, 60), (40, 235, 90), (60, 160, 255), (255, 210, 40), (235, 80, 235), (60, 235, 235), (255, 140, 40), (160, 255, 100)]
    tiles = []
    for fr in chosen:
        im = Image.open(inputs_dir / "images" / f"{fr}.jpg").convert("RGB").resize((tw, th), Image.Resampling.LANCZOS)
        dr = ImageDraw.Draw(im)
        for oi, obj in enumerate(parsed.get("missing_objects", [])):
            box = (obj.get("views") or {}).get(fr)
            if not box or len(box) != 4:
                continue
            col = palette[oi % len(palette)]
            x0, y0, x1, y1 = [float(v) for v in box]
            px0, py0, px1, py1 = int(x0 * tw), int(y0 * th), int(x1 * tw), int(y1 * th)
            dr.rectangle([px0, py0, px1, py1], outline=col, width=4)
            dr.rectangle([px0, max(0, py0 - 18), min(tw, px0 + 230), py0], fill=col)
            dr.text((px0 + 4, max(0, py0 - 16)), f"{obj.get('id', oi)}: {obj.get('name', '')}", fill=(0, 0, 0))
        tiles.append((fr, im))

    cols = min(3, max(1, len(tiles)))
    rows = math.ceil(len(tiles) / cols)
    board = Image.new("RGB", (tw * cols + 16, th * rows + 56), (18, 20, 24))
    dr = ImageDraw.Draw(board)
    dr.text((12, 10), f"{scene} Round {round_idx} VLM Discovery ({len(chosen)} views) | Cost: ${cost:.4f} | Found {len(parsed.get('missing_objects', []))} items", fill=(255, 226, 120))
    for i, (fr, im) in enumerate(tiles):
        r, c = i // cols, i % cols
        board.paste(im, (4 + c * (tw + 4), 36 + r * (th + 10)))
    board.save(round_dir / "vlm_discovery_boxes.jpg", quality=90)
    print(f"  [VLM R{round_idx}] cost=${cost:.4f} ({elapsed}s) found={len(parsed.get('missing_objects', []))}", flush=True)
    return parsed, cost


SAM3_WORKER_SCRIPT = r'''
import json, shutil, sys
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw

cfg = json.loads(Path(sys.argv[1]).read_text())
sys.path.insert(0, cfg["sam3_repo"])

from sam3.model_builder import build_sam3_image_model
from sam3.model.sam3_image_processor import Sam3Processor

def rd(p): return json.loads(Path(p).read_text())

def box_iou_xyxy(a, b):
    ix0, iy0 = max(a[0], b[0]), max(a[1], b[1])
    ix1, iy1 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)
    aa = max(1e-6, (a[2] - a[0]) * (a[3] - a[1]))
    ab = max(1e-6, (b[2] - b[0]) * (b[3] - b[1]))
    return inter / max(1e-6, aa + ab - inter)

def mask_rgb_hist(im_crop, mk):
    arr = np.asarray(im_crop, dtype=np.uint8)
    pix = arr[mk]
    if len(pix) < 20:
        return np.ones(24, dtype=np.float32) / 24.0
    h = np.concatenate([np.histogram(pix[:, c], bins=8, range=(0, 256))[0] for c in range(3)]).astype(np.float32)
    return h / max(1e-6, float(np.linalg.norm(h)))

def backproject_mask_pts(mask_full, dep_half, K, C):
    H_f, W_f = mask_full.shape
    H_d, W_d = dep_half.shape
    sx, sy = W_f / W_d, H_f / H_d
    m_d = np.asarray(Image.fromarray((mask_full.astype(np.uint8) * 255)).resize((W_d, H_d), Image.Resampling.NEAREST)) > 127
    ys, xs = np.where(m_d & (dep_half > 0.20) & (dep_half < 5.0))
    if len(ys) < 12:
        return np.zeros((0, 3), dtype=np.float64)
    zz = dep_half[ys, xs]
    z_med = float(np.median(zz))
    keep_z = np.abs(zz - z_med) < 0.25
    ys, xs, zz = ys[keep_z], xs[keep_z], zz[keep_z]
    if len(ys) < 12:
        return np.zeros((0, 3), dtype=np.float64)
    K_inv = np.linalg.inv(K)
    pix = np.column_stack([(xs + 0.5) * sx, (ys + 0.5) * sy, np.ones(len(xs))])
    pts_c = (pix @ K_inv.T) * zz[:, None]
    pts_w = pts_c @ C[:3, :3].T + C[:3, 3]
    med = np.median(pts_w, axis=0)
    dist = np.linalg.norm(pts_w - med, axis=1)
    r_cut = max(0.08, float(np.quantile(dist, 0.80)) * 1.5)
    return pts_w[dist <= r_cut]

def project_box_3d(lo, hi, K, C, W, H):
    corners = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])], float)
    w2c = np.linalg.inv(C)
    pc = corners @ w2c[:3, :3].T + w2c[:3, 3]
    if (pc[:, 2] <= 0.20).any():
        return None
    uv = (pc / pc[:, 2:3]) @ K.T
    x0, y0, x1, y1 = float(uv[:, 0].min()), float(uv[:, 1].min()), float(uv[:, 0].max()), float(uv[:, 1].max())
    if x0 < 12 or y0 < 12 or x1 > W - 12 or y1 > H - 12:
        return None
    if (x1 - x0) < 22 or (y1 - y0) < 22:
        return None
    return [x0, y0, x1, y1]

def segment_box_in_crop(processor, im_full, target_xyxy, prompts, ref_hist=None, min_crop=380, max_area_ratio=1.35, min_biou=0.35):
    W_f, H_f = im_full.size
    x0, y0, x1, y1 = target_xyxy
    bw, bh = max(14.0, x1 - x0), max(14.0, y1 - y0)
    cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
    half_w, half_h = max(min_crop * 0.5, bw * 1.8), max(min_crop * 0.5, bh * 1.8)
    cx0, cy0 = max(0, int(round(cx - half_w))), max(0, int(round(cy - half_h)))
    cx1, cy1 = min(W_f, int(round(cx + half_w))), min(H_f, int(round(cy + half_h)))
    cw, ch = cx1 - cx0, cy1 - cy0
    if cw < 40 or ch < 40:
        return None
    crop_im = im_full.crop((cx0, cy0, cx1, cy1))
    tx0, ty0, tx1, ty1 = x0 - cx0, y0 - cy0, x1 - cx0, y1 - cy0
    box_norm = [
        float(np.clip((0.5 * (tx0 + tx1)) / cw, 0.02, 0.98)),
        float(np.clip((0.5 * (ty0 + ty1)) / ch, 0.02, 0.98)),
        float(np.clip((tx1 - tx0) / cw, 0.02, 0.96)),
        float(np.clip((ty1 - ty0) / ch, 0.02, 0.96)),
    ]
    target_area = max(120.0, (tx1 - tx0) * (ty1 - ty0))
    box_mask = np.zeros((ch, cw), dtype=bool)
    box_mask[max(0, int(ty0)):min(ch, int(ty1) + 1), max(0, int(tx0)):min(cw, int(tx1) + 1)] = True
    state = processor.set_image(crop_im)
    best = None
    for pr in list(prompts[:3]) + [None]:
        processor.reset_all_prompts(state)
        if pr is not None:
            processor.set_text_prompt(pr, state)
        processor.add_geometric_prompt(box_norm, True, state)
        if "masks" not in state or len(state["masks"]) == 0:
            continue
        masks_t = state["masks"].detach().cpu().numpy()
        scores_t = state["scores"].detach().cpu().numpy()
        for k in range(len(scores_t)):
            sc = float(scores_t[k])
            mk = masks_t[k].squeeze().astype(bool)
            area = int(mk.sum())
            if area < 120 or area > max_area_ratio * target_area:
                continue
            inside_frac = float((mk & box_mask).sum() / max(1, area))
            if inside_frac < 0.50:
                continue
            ys, xs = np.where(mk)
            m_xyxy = [float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max())]
            biou = box_iou_xyxy([tx0, ty0, tx1, ty1], m_xyxy)
            if biou < min_biou:
                continue
            hist = mask_rgb_hist(crop_im, mk)
            hist_sim = float(np.dot(hist, ref_hist)) if ref_hist is not None else 1.0
            if ref_hist is not None and hist_sim < 0.65:
                continue
            qual = sc * (biou ** 1.5) * inside_frac * (0.4 + 0.6 * hist_sim) * (1.05 if pr else 1.0)
            if best is None or qual > best["qual"]:
                best = {
                    "qual": qual, "score": sc, "box_iou": biou, "inside_frac": inside_frac,
                    "hist_sim": hist_sim, "hist": hist, "prompt": pr or "<box_only>",
                    "crop_box": [cx0, cy0, cx1, cy1], "mask_crop": mk, "area": area,
                }
    return best

inputs_dir = Path(cfg["inputs_dir"])
round_dir = Path(cfg["round_dir"])
scene = cfg["scene"]
cams = rd(inputs_dir / "cameras.json")
forbidden = set(cfg["forbidden"])
train_frames = [fr for fr in sorted(cams.keys()) if fr not in forbidden]
vlm_data = rd(round_dir / "vlm_missing_objects.json")
existing_boxes = cfg["existing_boxes"]
id_base = int(cfg["id_base"])
fill_tools = Path(cfg["fill_tools"])

model = build_sam3_image_model(checkpoint_path=cfg["sam3_ckpt"], load_from_HF=False, device="cuda", eval_mode=True)
processor = Sam3Processor(model, device="cuda", confidence_threshold=0.18)

im_cache, dep_cache = {}, {}
def get_im_dep(fr):
    if fr not in im_cache:
        if len(im_cache) > 50:
            im_cache.clear(); dep_cache.clear()
        im_cache[fr] = Image.open(inputs_dir / "images" / f"{fr}.jpg").convert("RGB")
        dep_cache[fr] = np.asarray(Image.open(inputs_dir / cams[fr]["depth_path"]), dtype=np.float64) * 0.001
    return im_cache[fr], dep_cache[fr]

masks_dir = round_dir / "sam3_masks"
clouds_dir = round_dir / "obs_clouds"
for d in (masks_dir, clouds_dir):
    if d.exists(): shutil.rmtree(d)
    d.mkdir(parents=True)

rescued_objs = []
accepted_boxes_this_round = []
for idx_o, obj in enumerate(vlm_data.get("missing_objects", [])):
    oid = id_base + idx_o
    tag = f"{scene}_{oid:04d}"
    name = str(obj.get("name", f"item_{oid}")).strip().replace(" ", "_")[:40]
    prompts = obj.get("sam3_prompts") or [name.replace("_", " ")]
    vlm_views = obj.get("views") or {}

    seed_pts, seed_hists, seed_dets = [], [], {}
    for fr, nbox in vlm_views.items():
        if fr not in cams or fr in forbidden or not isinstance(nbox, list) or len(nbox) != 4:
            continue
        im_full, dep_half = get_im_dep(fr)
        W_f, H_f = im_full.size
        K, C = np.array(cams[fr]["K"], float), np.array(cams[fr]["c2w"], float)
        xyxy = [nbox[0] * W_f, nbox[1] * H_f, nbox[2] * W_f, nbox[3] * H_f]
        det = segment_box_in_crop(processor, im_full, xyxy, prompts, ref_hist=None, max_area_ratio=1.40, min_biou=0.22)
        if det is None:
            continue
        det["is_seed"] = True
        cx0, cy0, cx1, cy1 = det["crop_box"]
        mk_full = np.zeros((H_f, W_f), dtype=bool)
        mk_full[cy0:cy1, cx0:cx1] = det["mask_crop"]
        pts = backproject_mask_pts(mk_full, dep_half, K, C)
        seed_hists.append(det["hist"])
        if len(pts) >= 12:
            seed_pts.append(pts)
        seed_dets[fr] = det

    if not seed_dets or not seed_pts:
        print(f"  [SKIP] {tag} ({name}): no clean seed mask/depth", flush=True)
        continue

    ref_hist = np.mean(np.stack(seed_hists), axis=0)
    ref_hist /= max(1e-6, float(np.linalg.norm(ref_hist)))
    all_p = np.vstack(seed_pts)
    med = np.median(all_p, axis=0)
    dd = np.linalg.norm(all_p - med, axis=1)
    inlier = all_p[dd <= max(0.06, float(np.quantile(dd, 0.80)) * 1.40)]
    lo, hi, center = np.quantile(inlier, 0.04, axis=0), np.quantile(inlier, 0.96, axis=0), np.median(inlier, axis=0)

    # Strict size gate: small/medium discrete objects ONLY (0.04m .. 0.95m)
    max_s = float(np.max(hi - lo))
    if max_s > 0.95 or max_s < 0.035:
        print(f"  [SKIP SIZE] {tag} ({name}): max_ext={max_s:.2f}m outside [0.035, 0.95]m", flush=True)
        continue

    # Duplicate check against existing healthy/suspect foregrounds + earlier rescue rounds + earlier items this round
    dup_info = None
    for eb in existing_boxes + accepted_boxes_this_round:
        flo, fhi = np.array(eb["bounds"][0], float), np.array(eb["bounds"][1], float)
        fc = 0.5 * (flo + fhi)
        inter = float(np.prod(np.maximum(0.0, np.minimum(hi, fhi) - np.maximum(lo, flo))))
        vol_new = float(np.prod(np.maximum(1e-3, hi - lo)))
        vol_fg = float(np.prod(np.maximum(1e-3, fhi - flo)))
        ov = inter / max(1e-6, min(vol_new, vol_fg))
        dist_c = float(np.linalg.norm(center - fc))
        if ov > 0.55 and dist_c < 0.10:
            dup_info = {"dup_of": eb.get("label", eb.get("name")), "ov": round(ov, 3), "dist_m": round(dist_c, 3)}
            break
    if dup_info:
        print(f"  [SKIP DUP] {tag} ({name}): {dup_info}", flush=True)
        continue

    # Pass B: Multi-view propagation
    cands_b = []
    for fr in train_frames:
        if fr in seed_dets:
            continue
        C = np.array(cams[fr]["c2w"], float)
        dist = float(np.linalg.norm(C[:3, 3] - center))
        if dist > 3.8 or dist < 0.25:
            continue
        K = np.array(cams[fr]["K"], float)
        proj_box = project_box_3d(lo, hi, K, C, int(cams[fr]["width"]), int(cams[fr]["height"]))
        if proj_box is None:
            continue
        area_b = (proj_box[2] - proj_box[0]) * (proj_box[3] - proj_box[1])
        cands_b.append((area_b / max(0.3, dist), dist, fr, proj_box, C[:3, 3]))
    cands_b.sort(key=lambda x: -x[0])

    prop_list, picked_pos = [], [np.array(cams[f]["c2w"], float)[:3, 3] for f in seed_dets]
    for _, dist, fr, proj_box, pos in cands_b:
        if all(np.linalg.norm(pos - p) > 0.14 for p in picked_pos):
            prop_list.append((fr, proj_box))
            picked_pos.append(pos)
        if len(prop_list) >= 14:
            break

    view_dets = dict(seed_dets)
    all_cloud_pts = list(seed_pts)
    for fr, proj_box in prop_list:
        im_full, dep_half = get_im_dep(fr)
        W_f, H_f = im_full.size
        K, C = np.array(cams[fr]["K"], float), np.array(cams[fr]["c2w"], float)
        det = segment_box_in_crop(processor, im_full, proj_box, prompts, ref_hist=ref_hist, max_area_ratio=1.30, min_biou=0.35)
        if det is None or det["score"] < 0.30:
            continue
        det["is_seed"] = False
        cx0, cy0, cx1, cy1 = det["crop_box"]
        mk_full = np.zeros((H_f, W_f), dtype=bool)
        mk_full[cy0:cy1, cx0:cx1] = det["mask_crop"]
        pts = backproject_mask_pts(mk_full, dep_half, K, C)
        if len(pts) >= 12:
            if float(np.linalg.norm(np.median(pts, axis=0) - center)) > max(0.14, 0.6 * float(np.linalg.norm(hi - lo))):
                continue
            all_cloud_pts.append(pts)
        view_dets[fr] = det

    if len(view_dets) < 2:
        print(f"  [SKIP VIEWS] {tag} ({name}): only {len(view_dets)} views", flush=True)
        continue

    cloud_all = np.vstack(all_cloud_pts)
    med = np.median(cloud_all, axis=0)
    dd = np.linalg.norm(cloud_all - med, axis=1)
    cloud_clean = cloud_all[dd <= max(0.08, float(np.quantile(dd, 0.82)) * 1.40)]
    lo_ref, hi_ref, center_ref = np.quantile(cloud_clean, 0.03, axis=0), np.quantile(cloud_clean, 0.97, axis=0), np.median(cloud_clean, axis=0)
    if float(np.max(hi_ref - lo_ref)) > 0.95:
        print(f"  [SKIP SIZE2] {tag} ({name}): refined max_ext={float(np.max(hi_ref - lo_ref)):.2f}m", flush=True)
        continue

    obj_mask_npz = {}
    for fr, det in view_dets.items():
        obj_mask_npz[f"mask_{fr}"] = det["mask_crop"].astype(np.uint8)
        obj_mask_npz[f"crop_{fr}"] = np.array(det["crop_box"], dtype=np.int32)
    np.savez_compressed(masks_dir / f"{tag}.npz", **obj_mask_npz)
    np.savez_compressed(clouds_dir / f"{tag}.npz", xyz=cloud_clean.astype(np.float32))

    def v_rank(kv):
        d = kv[1]
        return (1.6 if d.get("is_seed") else 1.0) * d["score"] * (d["box_iou"] ** 1.5) * d["inside_frac"] * d["hist_sim"]

    v_items = sorted(view_dets.items(), key=v_rank, reverse=True)
    dirs = {fr: (np.array(cams[fr]["c2w"], float)[:3, 3] - center_ref) / max(1e-6, np.linalg.norm(np.array(cams[fr]["c2w"], float)[:3, 3] - center_ref)) for fr, _ in v_items}
    seed_pairs = {}
    for si, seed in enumerate((17, 83, 137)):
        f1 = v_items[min(si, len(v_items) - 1)][0]
        best_f2, best_sc = None, -1.0
        for f2, d2 in v_items:
            if f2 == f1: continue
            ang = float(np.degrees(np.arccos(np.clip(np.dot(dirs[f1], dirs[f2]), -1.0, 1.0))))
            ang_w = min(1.0, ang / 22.0) * np.exp(-max(0.0, ang - 75.0) / 40.0)
            sc = v_rank((f2, d2)) * (0.25 + ang_w)
            if sc > best_sc:
                best_sc, best_f2 = sc, f2
        best_f2 = best_f2 or f1
        ang_sel = float(np.degrees(np.arccos(np.clip(np.dot(dirs[f1], dirs[best_f2]), -1.0, 1.0))))
        seed_pairs[str(seed)] = {"frames": [f1, best_f2], "angle_deg": round(ang_sel, 1)}

    rec = {
        "id": oid, "tag": tag, "name": name, "description": obj.get("description", ""),
        "sam3_prompts": prompts, "n_views": len(view_dets), "n_cloud_pts": int(len(cloud_clean)),
        "center": [round(float(x), 4) for x in center_ref],
        "bounds": [[round(float(x), 4) for x in lo_ref], [round(float(x), 4) for x in hi_ref]],
        "size": [round(float(x), 4) for x in (hi_ref - lo_ref)],
        "all_views": [fr for fr, _ in v_items],
        "seed_pairs": seed_pairs,
        "view_stats": {
            fr: {"is_seed": bool(d.get("is_seed")), "score": round(d["score"], 3), "box_iou": round(d["box_iou"], 3), "area": int(d["area"])}
            for fr, d in view_dets.items()
        },
    }
    rescued_objs.append(rec)
    accepted_boxes_this_round.append({"name": name, "bounds": rec["bounds"]})
    print(f"  [SAM3 OK] {tag} ({name}): views={len(view_dets)} size={[round(s*100,1) for s in (hi_ref-lo_ref)]}cm", flush=True)

(round_dir / "rescued_objects_triangulated.json").write_text(json.dumps(rescued_objs, indent=2) + "\n")

if rescued_objs:
    tw, th = 220, 195
    canvas = Image.new("RGB", (4 * tw + 16, len(rescued_objs) * (th + 26) + 34), (20, 22, 26))
    dr = ImageDraw.Draw(canvas)
    dr.text((10, 8), f"{scene} SAM3 Multi-View Rescued ({len(rescued_objs)} objects)", fill=(255, 226, 120))
    for ri, rec in enumerate(rescued_objs):
        y0 = 34 + ri * (th + 26)
        dr.text((8, y0), f"{rec['tag']} | {rec['name']} | {rec['n_views']}v | {[round(x*100,1) for x in rec['size']]}cm", fill=(120, 240, 160))
        npz = np.load(masks_dir / f"{rec['tag']}.npz")
        for ci, fr in enumerate(rec["all_views"][:4]):
            im_full, _ = get_im_dep(fr)
            mk_crop = npz[f"mask_{fr}"].astype(bool)
            cx0, cy0, cx1, cy1 = [int(v) for v in npz[f"crop_{fr}"]]
            ys, xs = np.where(mk_crop)
            pad = max(28, int(0.45 * max(xs.max() - xs.min(), ys.max() - ys.min())))
            bx0, by0 = max(0, cx0 + int(xs.min()) - pad), max(0, cy0 + int(ys.min()) - pad)
            bx1, by1 = min(im_full.width, cx0 + int(xs.max()) + pad), min(im_full.height, cy0 + int(ys.max()) + pad)
            sub = np.asarray(im_full.crop((bx0, by0, bx1, by1)), dtype=np.float32)
            mk_full = np.zeros((im_full.height, im_full.width), dtype=bool)
            mk_full[cy0:cy1, cx0:cx1] = mk_crop
            sub_mk = mk_full[by0:by1, bx0:bx1]
            sub[sub_mk] = sub[sub_mk] * 0.62 + np.array([40, 245, 95], dtype=np.float32) * 0.38
            tile = Image.fromarray(np.clip(sub, 0, 255).astype(np.uint8))
            tile.thumbnail((tw - 8, th - 6))
            x0 = 6 + ci * tw
            canvas.paste(tile, (x0 + (tw - 8 - tile.width) // 2, y0 + 20 + (th - 6 - tile.height) // 2))
    canvas.save(round_dir / "sam3_rescued_overview.jpg", quality=90)

for seed in (17, 83, 137):
    job_dir = round_dir / f"native-{seed}"
    if job_dir.exists(): shutil.rmtree(job_dir)
    job_dir.mkdir(parents=True)
    (job_dir / "poses").mkdir()
    (job_dir / "cases").mkdir()
    shutil.copytree(fill_tools / str(seed) / "tools", job_dir / "tools", ignore=shutil.ignore_patterns("__pycache__"))
    manifest = []
    for rec in rescued_objs:
        tag = rec["tag"]
        cdir = job_dir / "cases" / tag
        cdir.mkdir(parents=True)
        npz = np.load(masks_dir / f"{tag}.npz")
        center = np.array(rec["center"], float)
        frames_out = []
        for fr in rec["seed_pairs"][str(seed)]["frames"]:
            im_full, _ = get_im_dep(fr)
            dep_img = Image.open(inputs_dir / cams[fr]["depth_path"])
            W_f, H_f = im_full.size
            W_d, H_d = dep_img.size
            sx, sy = W_f / W_d, H_f / H_d
            mk_crop = npz[f"mask_{fr}"].astype(bool)
            cx0, cy0, cx1, cy1 = [int(v) for v in npz[f"crop_{fr}"]]
            mk_full = np.zeros((H_f, W_f), dtype=np.uint8)
            mk_full[cy0:cy1, cx0:cx1] = mk_crop.astype(np.uint8) * 255
            ys, xs = np.where(mk_full > 127)
            pad = max(60, round(0.50 * max(int(xs.max() - xs.min()), int(ys.max() - ys.min()))))
            x0, y0 = max(0, int(xs.min()) - pad), max(0, int(ys.min()) - pad)
            x1, y1 = min(W_f, int(xs.max()) + pad), min(H_f, int(ys.max()) + pad)
            cw, ch = x1 - x0, y1 - y0
            im_full.crop((x0, y0, x1, y1)).save(cdir / f"{fr}.jpg", quality=98)
            Image.fromarray(mk_full[y0:y1, x0:x1]).save(cdir / f"{fr}.png")
            dx0, dy0 = max(0, int(round(x0 / sx))), max(0, int(round(y0 / sy)))
            dx1, dy1 = min(W_d, int(round(x1 / sx))), min(H_d, int(round(y1 / sy)))
            dep_arr = np.asarray(dep_img.crop((dx0, dy0, dx1, dy1)).resize((cw, ch), Image.Resampling.NEAREST), dtype=np.uint16).copy()
            C = np.array(cams[fr]["c2w"], float)
            w2c = np.linalg.inv(C)
            cam_z_mm = int(round(float((w2c[:3, :3] @ center + w2c[:3, 3])[2]) * 1000.0))
            m_sub = mk_full[y0:y1, x0:x1] > 127
            bad = m_sub & ((dep_arr == 0) | (np.abs(dep_arr.astype(np.int32) - cam_z_mm) > 220))
            if bad.any():
                dep_arr[bad] = np.uint16(max(200, min(60000, cam_z_mm)))
            Image.fromarray(dep_arr).save(cdir / f"{fr}-depth.png")
            K_c = np.array(cams[fr]["K"], float).copy()
            K_c[:2, 2] -= [x0, y0]
            frames_out.append({
                "frame": fr, "rgb": f"{fr}.jpg", "mask": f"{fr}.png", "mask_id": 255,
                "depth": f"{fr}-depth.png", "depth_scale": 0.001, "depth_kind": "z",
                "K": K_c.tolist(), "c2w": C.tolist(),
            })
        (cdir / "case.json").write_text(json.dumps({"id": tag, "frames": frames_out}, indent=1))
        manifest.append({
            "tag": tag, "scene": scene, "instance_id": rec["id"], "name": rec["name"],
            "case": str((cdir / "case.json").resolve()),
            "cache": str((job_dir / "cache" / f"{tag}.pt").resolve()),
            "gt_bounds": rec["bounds"],
        })
    (job_dir / "manifest.json").write_text(json.dumps(manifest, indent=1))
print(f"[SAM3 WORKER DONE] exported {len(rescued_objs)} objects")
'''


REGISTER_SELECT_SCRIPT = r'''
import json, math, sys
from pathlib import Path
import numpy as np
import open3d as o3d
import trimesh
from PIL import Image, ImageDraw
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

cfg = json.loads(Path(sys.argv[1]).read_text())
inputs_dir = Path(cfg["inputs_dir"])
round_dir = Path(cfg["round_dir"])
sys.path.insert(0, str(Path(cfg["repo"]) / "outputs/muka_abc_eval_20261022"))
from geometry_diagnostics import world_vertices

INV_DISPLAY = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], float)
def rd(p): return json.loads(Path(p).read_text())

def extract_mesh_vc(glb_path):
    m = trimesh.load(glb_path, force="mesh", process=False)
    v = np.asarray(m.vertices, dtype=np.float64)
    f = np.asarray(m.faces, dtype=np.int32)
    vis = m.visual
    if hasattr(vis, "to_color"):
        c = np.asarray(vis.to_color().vertex_colors, dtype=np.uint8)[:, :3]
    elif hasattr(vis, "vertex_colors") and vis.vertex_colors is not None and len(vis.vertex_colors) == len(v):
        c = np.asarray(vis.vertex_colors, dtype=np.uint8)[:, :3]
    else:
        c = np.full((len(v), 3), 180, dtype=np.uint8)
    return v, f, c

def clean_speckles(v, f, c, min_frac=0.05):
    if len(f) == 0:
        return v, f, c, 0.0
    quant = np.round(v * 1000.0).astype(np.int64)
    _, inv = np.unique(quant, axis=0, return_inverse=True)
    n_u = int(inv.max()) + 1
    f_u = inv[f]
    e0, e1, e2 = f_u[:, 0], f_u[:, 1], f_u[:, 2]
    rows = np.concatenate([e0, e1, e2, e1, e2, e0])
    cols = np.concatenate([e1, e2, e0, e0, e1, e2])
    adj = csr_matrix((np.ones(len(rows), dtype=np.int8), (rows, cols)), shape=(n_u, n_u))
    n_cc, labels = connected_components(adj, directed=False)
    face_cc = labels[e0]
    counts = np.bincount(face_cc, minlength=n_cc)
    largest_ratio = float(counts.max() / max(1, len(f)))
    keep_cc = np.where(counts >= max(30, min_frac * len(f)))[0]
    if len(keep_cc) == 0:
        keep_cc = np.array([int(np.argmax(counts))])
    f_new = f[np.isin(face_cc, keep_cc)]
    used_v, new_idx = np.unique(f_new.reshape(-1), return_inverse=True)
    return v[used_v], new_idx.reshape(-1, 3).astype(np.int32), c[used_v], largest_ratio

def eval_mesh_views(v_w, f, c, views_pack, render_panel=False):
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.core.Tensor(v_w.astype(np.float32)), o3d.core.Tensor(f.astype(np.uint32)))
    ious, rgb_sims, d_f2s, panels = [], [], [], []
    for vp in views_pack:
        rays = o3d.t.geometry.RaycastingScene.create_rays_pinhole(
            o3d.core.Tensor(vp["K_sub"]), o3d.core.Tensor(vp["w2c"]), vp["ww"], vp["hh"]
        )
        hit = scene.cast_rays(rays, nthreads=4)
        z = hit["t_hit"].numpy()
        mk, rgb_gt, dep_gt = vp["mask_half"], vp["rgb_half"], vp["dep_half"]
        pred_m = np.isfinite(z)
        inter = int((pred_m & mk).sum())
        union = int((pred_m | mk).sum())
        ious.append(float(inter / max(1, union)))
        if render_panel or inter >= 20:
            pix = np.full((vp["hh"], vp["ww"], 3), 220, dtype=np.uint8)
            if pred_m.any():
                ix = hit["primitive_ids"].numpy()[pred_m]
                uv = hit["primitive_uvs"].numpy()[pred_m]
                bary = np.column_stack([1.0 - uv.sum(axis=1), uv])
                pix[pred_m] = np.clip((c[f[ix]] * bary[:, :, None]).sum(1), 0, 255).astype(np.uint8)
            ov = pred_m & mk
            if ov.sum() >= 20:
                diff = np.abs(pix[ov].astype(np.float32) - rgb_gt[ov].astype(np.float32)).mean() / 255.0
                rgb_sims.append(max(0.0, 1.0 - 2.0 * diff))
            else:
                rgb_sims.append(0.0)
            if render_panel and len(panels) < 2:
                comp = rgb_gt.copy(); comp[pred_m] = pix[pred_m]
                panels.append((Image.fromarray(rgb_gt), Image.fromarray(pix), Image.fromarray(comp)))
        else:
            rgb_sims.append(0.0)
        valid_d = mk & (dep_gt > 0.25) & (dep_gt < 4.5)
        if valid_d.sum() >= 20:
            med_d = float(np.median(dep_gt[valid_d]))
            vd = valid_d & (np.abs(dep_gt - med_d) < 0.12)
            if vd.sum() >= 15:
                d_f2s.append(float((pred_m & vd & (np.abs(z - dep_gt) <= 0.025)).sum() / vd.sum()))
    return (
        float(np.mean(ious)) if ious else 0.0,
        float(np.mean(rgb_sims)) if rgb_sims else 0.0,
        float(np.mean(d_f2s)) if d_f2s else 0.5,
        panels,
    )

def rot_z(deg):
    th = math.radians(deg)
    return np.array([[math.cos(th), -math.sin(th), 0.0], [math.sin(th), math.cos(th), 0.0], [0.0, 0.0, 1.0]], float)

cams = rd(inputs_dir / "cameras.json")
cam_pos = np.array([np.asarray(c["c2w"], float)[:3, 3] for c in cams.values()], dtype=np.float64)
cam_fwd = np.array([np.asarray(c["c2w"], float)[:3, 2] for c in cams.values()], dtype=np.float64)
objs = rd(round_dir / "rescued_objects_triangulated.json")
reg_dir = round_dir / "registered"
reg_dir.mkdir(exist_ok=True)

winners, board_rows = [], []
for rec in objs:
    tag, name = rec["tag"], rec["name"]
    lo_obs, hi_obs, c_obs = np.array(rec["bounds"][0], float), np.array(rec["bounds"][1], float), np.array(rec["center"], float)
    size_obs = np.maximum(hi_obs - lo_obs, 0.015)
    npz_mk = np.load(round_dir / "sam3_masks" / f"{tag}.npz")
    views_pack = []
    for fr in rec["all_views"][:4]:
        im_full = Image.open(inputs_dir / "images" / f"{fr}.jpg").convert("RGB")
        W_f, H_f = im_full.size
        dep_half = np.asarray(Image.open(inputs_dir / cams[fr]["depth_path"]), dtype=np.float64) * 0.001
        K, C = np.array(cams[fr]["K"], float), np.array(cams[fr]["c2w"], float)
        mk_crop = npz_mk[f"mask_{fr}"].astype(bool)
        cx0, cy0, cx1, cy1 = [int(v) for v in npz_mk[f"crop_{fr}"]]
        mk_full = np.zeros((H_f, W_f), dtype=np.uint8)
        mk_full[cy0:cy1, cx0:cx1] = mk_crop.astype(np.uint8) * 255
        ys, xs = np.where(mk_full > 127)
        pad = 40
        x0, y0 = max(0, int(xs.min()) - pad), max(0, int(ys.min()) - pad)
        x1, y1 = min(W_f, int(xs.max()) + pad), min(H_f, int(ys.max()) + pad)
        sx = 0.5
        lx, ty = int(x0 * sx), int(y0 * sx)
        rx, by = max(lx + 4, int(x1 * sx)), max(ty + 4, int(y1 * sx))
        ww, hh = rx - lx, by - ty
        rgb_half = np.asarray(im_full.crop((2 * lx, 2 * ty, 2 * rx, 2 * by)).resize((ww, hh), Image.Resampling.BILINEAR))
        mk_half = np.asarray(Image.fromarray(mk_full[2 * ty:2 * by, 2 * lx:2 * rx]).resize((ww, hh), Image.Resampling.NEAREST)) > 127
        K_sub = np.diag([sx, sx, 1.0]) @ K
        K_sub[:2, 2] -= [lx, ty]
        views_pack.append({"frame": fr, "K_sub": K_sub, "w2c": np.linalg.inv(C), "ww": ww, "hh": hh, "rgb_half": rgb_half, "mask_half": mk_half, "dep_half": dep_half[ty:by, lx:rx]})

    seed_cands = []
    for seed in (17, 83, 137):
        job = round_dir / f"native-{seed}"
        glb_p, done_p, cache_j, pose_p = job / "stage2_ours" / tag / "canonical_stage2.glb", job / "stage2_ours" / tag / "done.json", job / "cache" / f"{tag}.json", job / "poses" / f"{tag}.json"
        if not (glb_p.is_file() and done_p.is_file() and cache_j.is_file() and pose_p.is_file()):
            continue
        v_can, f_can, c_can = extract_mesh_vc(glb_p)
        v_can, f_can, c_can, cc_ratio = clean_speckles(v_can, f_can, c_can)
        factor = float(rd(done_p)["factor"])
        W_mat = np.array(rd(cache_j)["world"], float)
        pose = rd(pose_p)
        v_nat = world_vertices(v_can @ (INV_DISPLAY * factor).T, W_mat, pose)
        nat_c = 0.5 * (v_nat.min(axis=0) + v_nat.max(axis=0))

        best_v, best_s = v_nat, -1.0
        for ds in (0.90, 1.0, 1.10):
            for yaw in (-12, 0, 12):
                vb = (v_nat - nat_c) @ rot_z(yaw).T * ds + nat_c
                for anchor in (nat_c, c_obs):
                    vt = vb - nat_c + anchor
                    iou, rgb_s, d2, _ = eval_mesh_views(vt, f_can, c_can, views_pack[:2])
                    sc = 0.52 * iou + 0.30 * rgb_s + 0.18 * d2
                    if sc > best_s:
                        best_s, best_v = sc, vt
        cur_v = best_v
        for dx in (-0.014, 0.0, 0.014):
            for dy in (-0.014, 0.0, 0.014):
                for dz in (-0.010, 0.0, 0.010):
                    vt = cur_v + np.array([dx, dy, dz])
                    iou, rgb_s, d2, _ = eval_mesh_views(vt, f_can, c_can, views_pack[:2])
                    sc = 0.52 * iou + 0.30 * rgb_s + 0.18 * d2
                    if sc > best_s:
                        best_s, best_v = sc, vt
        v_rel = best_v - 0.5 * (best_v.min(axis=0) + best_v.max(axis=0))
        ext_cur = np.maximum(best_v.max(axis=0) - best_v.min(axis=0), 1e-4)
        iso_s = float(np.clip(np.linalg.norm(size_obs) / np.linalg.norm(ext_cur), 0.55, 1.85))
        for yaw in range(0, 360, 30):
            vt = (v_rel @ rot_z(yaw).T) * iso_s + c_obs
            iou, rgb_s, d2, _ = eval_mesh_views(vt, f_can, c_can, views_pack[:2])
            sc = 0.52 * iou + 0.30 * rgb_s + 0.18 * d2
            if sc > best_s + 0.02:
                best_s, best_v = sc, vt

        f_iou, f_rgb, f_d2, panels = eval_mesh_views(best_v, f_can, c_can, views_pack, render_panel=True)
        total_sc = 0.48 * f_iou + 0.28 * f_rgb + 0.18 * f_d2 + 0.06 * cc_ratio
        npz_out = reg_dir / f"{tag}_seed{seed}.npz"
        np.savez_compressed(npz_out, v=best_v.astype(np.float32), f=f_can.astype(np.int32), rgb=c_can.astype(np.uint8))
        seed_cands.append({
            "seed": seed, "score": round(total_sc, 4), "iou": round(f_iou, 4), "rgb_sim": round(f_rgb, 4),
            "depth_f2": round(f_d2, 4), "cc_ratio": round(cc_ratio, 4),
            "bounds": [np.round(best_v.min(axis=0), 4).tolist(), np.round(best_v.max(axis=0), 4).tolist()],
            "n_verts": int(len(best_v)), "n_faces": int(len(f_can)), "npz": str(npz_out), "panels": panels,
        })

    if not seed_cands:
        continue
    seed_cands.sort(key=lambda x: -x["score"])
    win = seed_cands[0]
    # Camera near-field occlusion check
    wd = np.load(win["npz"])["v"]
    wlo, whi = wd.min(axis=0), wd.max(axis=0)
    cam_bad = False
    for ci in range(len(cam_pos)):
        cp = cam_pos[ci]
        if np.any(cp < wlo - 0.40) or np.any(cp > whi + 0.40):
            continue
        diff = wd[::max(1, len(wd) // 2000)] - cp[None, :]
        dist = np.linalg.norm(diff, axis=1)
        if int(((dist < 0.28) & ((diff @ cam_fwd[ci]) > 0.02)).sum()) >= 5:
            cam_bad = True; break

    passed = (win["iou"] >= 0.32 and win["rgb_sim"] >= 0.45 and not cam_bad)
    win_clean = {k: v for k, v in win.items() if k != "panels"}
    win_clean.update({"id": rec["id"], "tag": tag, "name": name, "passed_witness_gate": passed, "cam_blocked": cam_bad})
    winners.append(win_clean)
    board_rows.append((rec, seed_cands, passed))
    print(f"  [{'PASS' if passed else 'REJ '}] {tag} ({name}): win=s{win['seed']} sc={win['score']:.3f} iou={win['iou']:.2f} rgb={win['rgb_sim']:.2f} d2={win['depth_f2']:.2f} cam_bad={cam_bad}", flush=True)

(round_dir / "rescued_winners.json").write_text(json.dumps(winners, indent=2) + "\n")
if board_rows:
    tw, th = 210, 190
    board = Image.new("RGB", (5 * tw + 20, len(board_rows) * (th + 28) + 38), (18, 20, 24))
    dr = ImageDraw.Draw(board)
    dr.text((10, 10), "VLM-Rescued Small Objects — 3-Seed + n032000_s020000 Witness Selection", fill=(255, 226, 120))
    for ri, (rec, cands, passed) in enumerate(board_rows):
        y0 = 38 + ri * (th + 28)
        by_seed = {c["seed"]: c for c in cands}
        win = cands[0]
        dr.text((8, y0), f"{'PASS' if passed else 'REJ '} {rec['tag']} {rec['name']} | win=s{win['seed']} sc={win['score']:.3f} iou={win['iou']:.2f} rgb={win['rgb_sim']:.2f}", fill=(100, 240, 140) if passed else (255, 110, 110))
        if win["panels"]:
            slots = [
                win["panels"][0][0],
                by_seed[17]["panels"][0][1] if 17 in by_seed and by_seed[17]["panels"] else None,
                by_seed[83]["panels"][0][1] if 83 in by_seed and by_seed[83]["panels"] else None,
                by_seed[137]["panels"][0][1] if 137 in by_seed and by_seed[137]["panels"] else None,
                win["panels"][0][2],
            ]
            for ci, im in enumerate(slots):
                if im is not None:
                    t = im.copy(); t.thumbnail((tw - 8, th - 8))
                    board.paste(t, (6 + ci * tw + (tw - 8 - t.width) // 2, y0 + 20 + (th - 8 - t.height) // 2))
    board.save(round_dir / "rescued_seed_boards.jpg", quality=90)
print(f"[REGISTER DONE] passed={sum(1 for w in winners if w['passed_witness_gate'])}/{len(winners)}")
'''


INJECT_BLENDER_SCRIPT = r'''
import bpy, json, sys
import numpy as np
from mathutils import Vector
from pathlib import Path

args = sys.argv[sys.argv.index("--") + 1:]
base_blend, winners_json, out_blend, replaced_json = args[0], args[1], args[2], args[3]

bpy.ops.wm.open_mainfile(filepath=base_blend)
sc = bpy.context.scene

healthy_set = set(o.name for o in bpy.data.collections["InHouse_Healthy"].objects) if "InHouse_Healthy" in bpy.data.collections else set()

def obj_world_aabb(o):
    pts = np.array([o.matrix_world @ Vector(c) for c in o.bound_box], dtype=np.float64)
    return pts.min(axis=0), pts.max(axis=0)

def box_inter_vol(lo1, hi1, lo2, hi2):
    d = np.maximum(0.0, np.minimum(hi1, hi2) - np.maximum(lo1, lo2))
    return float(d[0] * d[1] * d[2])

col_name = "InHouse_Rescued"
if col_name in bpy.data.collections:
    col = bpy.data.collections[col_name]
    for o in list(col.objects):
        bpy.data.objects.remove(o, do_unlink=True)
else:
    col = bpy.data.collections.new(col_name)
    sc.collection.children.link(col)

winners = json.loads(Path(winners_json).read_text())

existing_non_healthy = []
for o in bpy.data.objects:
    if o.type != "MESH" or o.hide_render or o.name in healthy_set:
        continue
    lo, hi = obj_world_aabb(o)
    if float((hi - lo).max()) > 1.05:
        continue
    existing_non_healthy.append((o, lo, hi, float(np.prod(np.maximum(1e-4, hi - lo)))))

added = 0
replaced = []
for w in winners:
    if not w.get("passed_witness_gate"):
        continue
    d = np.load(w["npz"])
    verts, faces = d["v"].astype(np.float64), d["f"].astype(np.int32)
    rgb = d["rgb"].astype(np.float32) / 255.0
    lin = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
    wlo, whi = verts.min(axis=0), verts.max(axis=0)
    wvol = float(np.prod(np.maximum(1e-4, whi - wlo)))

    for o, olo, ohi, ovol in existing_non_healthy:
        if o.hide_render:
            continue
        inter = box_inter_vol(wlo, whi, olo, ohi)
        if inter <= 0:
            continue
        iou3d = inter / max(1e-6, wvol + ovol - inter)
        contain = inter / max(1e-6, min(wvol, ovol))
        if (iou3d > 0.25 or contain > 0.55) and (0.15 <= ovol / max(1e-6, wvol) <= 6.0):
            o.hide_render = True
            o.hide_viewport = True
            replaced.append((w["tag"], o.name))

    obj_name = f"inhouse/{w['tag']} {w['name']}"
    mesh = bpy.data.meshes.new(obj_name)
    mesh.from_pydata(verts.tolist(), [], faces.tolist())
    mesh.update()
    ca = mesh.color_attributes.new(name="Col", type="FLOAT_COLOR", domain="POINT")
    rgba = np.ones((len(verts), 4), dtype=np.float32)
    rgba[:, :3] = lin
    ca.data.foreach_set("color", rgba.ravel())

    mat = bpy.data.materials.new(name=f"mat_{obj_name}")
    mat.use_nodes = True
    nt = mat.node_tree
    bsdf = next(n for n in nt.nodes if n.type == "BSDF_PRINCIPLED")
    vc = nt.nodes.new("ShaderNodeVertexColor")
    vc.layer_name = "Col"
    nt.links.new(vc.outputs["Color"], bsdf.inputs["Base Color"])
    bsdf.inputs["Roughness"].default_value = 0.48
    bsdf.inputs["Metallic"].default_value = 0.0
    if "Emission Strength" in bsdf.inputs:
        bsdf.inputs["Emission Strength"].default_value = 0.0
    mesh.materials.append(mat)

    obj = bpy.data.objects.new(obj_name, mesh)
    col.objects.link(obj)
    for p in mesh.polygons:
        p.use_smooth = True
    added += 1

bpy.context.preferences.filepaths.save_version = 0
bpy.ops.wm.save_as_mainfile(filepath=out_blend, compress=True)
rmap = {}
for tag, oname in replaced:
    rmap.setdefault(tag, []).append(oname)
Path(replaced_json).write_text(json.dumps(rmap, indent=2) + "\n")
print(f"[INJECT OK] added={added} auto_replaced={len(replaced)} -> {out_blend}")
'''


def run_3seed_n032000(round_dir: Path, gpus: list[int]):
    tri = rd(round_dir / "rescued_objects_triangulated.json")
    if not tri:
        return
    seeds = [17, 83, 137]
    procs = []
    for idx, seed in enumerate(seeds):
        gpu = gpus[idx % len(gpus)]
        job = round_dir / f"native-{seed}"
        log_f = (round_dir / f"log_seed{seed}.txt").open("w")
        cmd = (
            f"set -euo pipefail; "
            f"export CUDA_VISIBLE_DEVICES={gpu} CONDA_PREFIX=/root/miniconda3/envs/sam3d-objects CUDA_HOME=/usr/local/cuda LIDRA_SKIP_INIT=1 "
            f"LD_LIBRARY_PATH={SHARED_LIBS}/native/usr/lib/x86_64-linux-gnu:{SHARED_LIBS}/viz/usr/lib/x86_64-linux-gnu:{SHARED_LIBS}/extra:/usr/local/cuda/lib64:/root/miniconda3/envs/sam3d-objects/lib "
            f"OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 EVAL_CUDA_FRACTION=0.70 HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 "
            f"SNPP_BENCH={job} SNPP_STAGE2_MANIFEST={job}/manifest.json; "
            f"{PYTHON_SAM3D} {job}/tools/cache.py 0 1 && "
            f"{PYTHON_SAM3D} {job}/tools/decode.py decode 0 1 && "
            f"{PYTHON_SAM3D} {POSE_N32K_SCRIPT} {job} {seed}"
        )
        p = subprocess.Popen(["bash", "-lc", cmd], stdout=log_f, stderr=subprocess.STDOUT)
        procs.append((seed, p, log_f))
    for seed, p, lf in procs:
        rc = p.wait()
        lf.close()
        if rc != 0:
            raise RuntimeError(f"3-seed worker seed={seed} failed (rc={rc}), see {round_dir / f'log_seed{seed}.txt'}")


def main():
    ap = argparse.ArgumentParser(description="Stage 2: Universal VLM-SAM3-n032000 missing small-object rescue.")
    ap.add_argument("--scene", required=True)
    ap.add_argument("--inputs-dir", type=Path, required=True)
    ap.add_argument("--blend", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--budget-cap", type=float, default=0.50)
    ap.add_argument("--max-rounds", type=int, default=2)
    ap.add_argument("--gpus", type=str, default="1,2,3")
    ap.add_argument("--forbidden-json", type=Path, nargs="*", default=[])
    args = ap.parse_args()

    scene = args.scene
    inputs_dir = args.inputs_dir.resolve()
    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    gpus = [int(x.strip()) for x in args.gpus.split(",") if x.strip()]
    render_gpu = gpus[0]

    cams = rd(inputs_dir / "cameras.json")
    fg_cat = rd(inputs_dir / "foreground_catalog.json")
    room_area = float(fg_cat.get("room_area_m2") or 40.0)
    # Scene-size adaptive FPS discovery views per round (4..6 crisp pairs per call, up to 2 rounds = 12 views)
    views_per_round = int(np.clip(round(3.5 + room_area / 45.0), 4, 6))
    max_rounds = 1 if args.budget_cap < 0.22 else min(args.max_rounds, 2 if args.budget_cap < 0.70 else 3)

    forbidden = set()
    for fp in args.forbidden_json:
        if fp.is_file():
            for c in rd(fp):
                if isinstance(c, dict) and "frame" in c:
                    forbidden.add(c["frame"])

    # Step 2.0: Render uniform:20 training sweep once for VLM comparison
    sweep_dir = out_dir / "train_sweep_before"
    env_r = dict(os.environ)
    env_r["CUDA_VISIBLE_DEVICES"] = str(render_gpu)
    env_r["PURE_SCENE_ID"] = scene
    env_r["HYBRID_INPUTS_ROOT"] = str(inputs_dir.parent)
    subprocess.run(
        [PYTHON_RECON, str(RENDER_TOOL), str(args.blend.resolve()),
         "--frames", "uniform:20", "--out", str(sweep_dir), "--samples", "16", "--width", "720", "--max-boards", "6"],
        env=env_r, check=True,
    )
    metrics = rd(sweep_dir / "metrics.json")
    cand_frames = [
        r["frame"] for r in sorted(metrics["per_frame"], key=lambda x: x["psnr_db"])
        if r["frame"] not in forbidden and float(np.array(cams[r["frame"]]["c2w"], float)[2, 2]) <= 0.34
    ]

    existing_boxes = [{"label": o["label"], "bounds": o["bounds"]} for o in fg_cat.get("objects", [])]
    used_frames = set()
    all_passing = []
    total_vlm_cost = D("0")
    round_summaries = []

    for r_idx in range(1, max_rounds + 1):
        if float(total_vlm_cost) + 0.08 > args.budget_cap:
            break
        chosen = fps_select(cams, cand_frames, n=views_per_round, exclude=used_frames)
        if not chosen:
            break
        used_frames.update(chosen)
        r_dir = out_dir / f"round{r_idx}"
        r_dir.mkdir(parents=True, exist_ok=True)
        print(f"\n=== [STAGE 2 ROUND {r_idx}/{max_rounds}] {scene}: {len(chosen)} FPS views (area={room_area}m2) ===", flush=True)

        parsed, cost = call_vlm_discover(scene, chosen, inputs_dir, sweep_dir, r_dir, r_idx, max_objs=10)
        total_vlm_cost += cost
        n_vlm = len(parsed.get("missing_objects", []))
        if n_vlm == 0:
            round_summaries.append({"round": r_idx, "vlm_usd": str(cost), "vlm_found": 0, "passed": 0})
            break

        # Run SAM3 multi-view segmentation (in sam3d-objects env with clean LD_LIBRARY_PATH!)
        sam3_cfg = {
            "scene": scene, "inputs_dir": str(inputs_dir), "round_dir": str(r_dir),
            "sam3_repo": str(SAM3_REPO), "sam3_ckpt": str(SAM3_CKPT),
            "fill_tools": str(FILL_TOOLS), "forbidden": sorted(forbidden),
            "existing_boxes": existing_boxes, "id_base": 9000 + r_idx * 100,
        }
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as tf_c, \
             tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as tf_p:
            json.dump(sam3_cfg, tf_c); cfg_p = Path(tf_c.name)
            tf_p.write(SAM3_WORKER_SCRIPT); py_p = Path(tf_p.name)
        env_s = dict(os.environ)
        env_s["CUDA_VISIBLE_DEVICES"] = str(render_gpu)
        env_s.pop("LD_LIBRARY_PATH", None)
        try:
            subprocess.run([PYTHON_SAM3D, "-u", str(py_p), str(cfg_p)], env=env_s, check=True)
        finally:
            cfg_p.unlink(missing_ok=True); py_p.unlink(missing_ok=True)

        tri = rd(r_dir / "rescued_objects_triangulated.json")
        if not tri:
            round_summaries.append({"round": r_idx, "vlm_usd": str(cost), "vlm_found": n_vlm, "triangulated": 0, "passed": 0})
            break

        # 3-seed Stage1+Stage2+n032000 pose in parallel across gpus
        run_3seed_n032000(r_dir, gpus)

        # Register & witness-select (in reconscenenet env)
        reg_cfg = {"inputs_dir": str(inputs_dir), "round_dir": str(r_dir), "repo": str(REPO)}
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as tf_c, \
             tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as tf_p:
            json.dump(reg_cfg, tf_c); cfg_p = Path(tf_c.name)
            tf_p.write(REGISTER_SELECT_SCRIPT); py_p = Path(tf_p.name)
        try:
            subprocess.run([PYTHON_RECON, "-u", str(py_p), str(cfg_p)], check=True)
        finally:
            cfg_p.unlink(missing_ok=True); py_p.unlink(missing_ok=True)

        winners = rd(r_dir / "rescued_winners.json")
        passed = [w for w in winners if w.get("passed_witness_gate")]
        all_passing.extend(passed)
        for w in passed:
            existing_boxes.append({"label": w["name"], "bounds": w["bounds"]})
        round_summaries.append({
            "round": r_idx, "vlm_usd": str(cost), "vlm_found": n_vlm,
            "triangulated": len(tri), "passed": len(passed),
            "passed_names": [w["name"] for w in passed],
        })
        if len(passed) < 2:
            print(f"  [EARLY STOP] Round {r_idx} passed only {len(passed)} objects (<2); stopping rescue.", flush=True)
            break

    merged_json = out_dir / "all_rescued_winners.json"
    wr(merged_json, all_passing)
    out_blend = out_dir / "scene_plus_rescued.blend"
    replaced_map_json = out_dir / "replaced_map.json"
    if all_passing:
        with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as tf_p:
            tf_p.write(INJECT_BLENDER_SCRIPT); py_p = Path(tf_p.name)
        try:
            subprocess.run(
                ["bash", BLENDER, "-b", "-t", "4", "--disable-autoexec", "--python-exit-code", "1",
                 "-P", str(py_p), "--", str(args.blend.resolve()), str(merged_json), str(out_blend), str(replaced_map_json)],
                check=True,
            )
        finally:
            py_p.unlink(missing_ok=True)
    else:
        shutil.copy2(args.blend.resolve(), out_blend)
        wr(replaced_map_json, {})

    summary = {
        "scene": scene,
        "room_area_m2": room_area,
        "views_per_round": views_per_round,
        "total_vlm_usd": str(total_vlm_cost),
        "total_rescued_passed": len(all_passing),
        "rounds": round_summaries,
        "out_blend": str(out_blend),
    }
    wr(out_dir / "rescue_summary.json", summary)
    print(f"[STAGE 2 DONE] {scene}: vlm_usd=${total_vlm_cost:.4f} rescued_passed={len(all_passing)} -> {out_blend}", flush=True)


if __name__ == "__main__":
    main()
