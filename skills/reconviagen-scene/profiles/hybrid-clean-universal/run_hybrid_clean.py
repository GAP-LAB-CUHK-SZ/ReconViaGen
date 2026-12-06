#!/usr/bin/env python3
"""Stage 1 (Universal Unified Hybrid Clean Astra Runner):
100% unified with Clean Pure Astra — minimal zero-hint prompt, crisp single-image inspection,
physical RGB disk isolation, native Blender 5.2 + programmatic PIL/numpy PBR textures,
strict AgX + zero non-light emissive audit, and single-trajectory milestone snapshotting.

Accepts arbitrary `--inputs-root` so it works on ANY scene and ANY budget with zero hardcoding.
"""
import argparse
import base64
import fcntl
import hashlib
import io
import json
import os
import re
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
import uuid
from decimal import Decimal as D
from pathlib import Path

from PIL import Image

REPO = Path("/root/csz/yingbo/reconviagen-scene")
THIS_DIR = Path(__file__).resolve().parent
RENDER_TOOL = THIS_DIR / "render_train_views.py"
BLENDER = str(REPO / "outputs/scannetpp_demo_supervision_20261125/blender.sh")
PYTHON = "/root/miniconda3/envs/reconscenenet/bin/python"
AUTH_CMD = ["/root/.local/bin/genux-api-key"]
ENDPOINT = "http://127.0.0.1:14000/v1"
MODEL = "gpt-6.2-astra"
LD_EXTRA = "/root/csz/yingbo/aha3d_rgb_from_empty_20261120/tools_runtime/lib:/root/csz/yingbo/reconviagen-scene/outputs/remesh_bench_20260930/glshim"

# Exact GPT-6.2-Astra tariff (90% prompt-cache discount on cached_tokens)
RATE_IN_UNCACHED = D("0.000010")
RATE_IN_CACHED = D("0.000001")
RATE_OUT = D("0.000040")

FORBIDDEN_PATTERNS = [
    r"mesh_aligned",
    r"segments_anno",
    r"segments\.json",
    r"/scans/",
    r"official\.json",
    r"select\.json",
    r"tune\.json",
    r"eval_sets",
    r"raw_arch_anchors",
    r"reference-instances",
    r"/truth/",
    r"scannetpp/v2/data",
    r"/zhenyu/",
    r"hybrid_universal_scaling",
    r"hybrid_v8_ab_routed",
    r"scannetpp_fair_equal",
    r"pure_astra_scaling_clean/inputs",
    r"hybrid_clean_scaling/inputs",
    r"hybrid_clean_universal_v1/inputs",
    r"hybrid_v8_embodied_usd1",
    r"pure_astra_agent",
]

TOOLS_SCHEMA = [
    {
        "type": "function",
        "name": "list_dir",
        "description": "List files and subdirectories inside the workspace (`work/` or `inputs/`).",
        "parameters": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Relative path from workspace root (e.g. '.', 'inputs', 'inputs/images')."},
            },
            "required": ["path"],
            "additionalProperties": False,
        },
        "strict": True,
    },
    {
        "type": "function",
        "name": "read_file",
        "description": "Read a text/code/JSON file inside `work/` or `inputs/` by line range.",
        "parameters": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Relative path from workspace root."},
                "start_line": {"type": "integer", "description": "1-based start line."},
                "end_line": {"type": "integer", "description": "1-based inclusive end line (max 350 lines per call)."},
            },
            "required": ["path", "start_line", "end_line"],
            "additionalProperties": False,
        },
        "strict": True,
    },
    {
        "type": "function",
        "name": "write_file",
        "description": "Create or overwrite a file inside `work/` (cannot modify `inputs/`).",
        "parameters": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Relative path inside `work/` (e.g. 'build.py', 'assets/shell.py')."},
                "content": {"type": "string", "description": "Full text content to write."},
            },
            "required": ["path", "content"],
            "additionalProperties": False,
        },
        "strict": True,
    },
    {
        "type": "function",
        "name": "edit_file",
        "description": "Replace an exact unique text block in an existing file inside `work/`.",
        "parameters": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Relative path inside `work/`."},
                "old_text": {"type": "string", "description": "Exact existing text to replace (must match uniquely)."},
                "new_text": {"type": "string", "description": "Replacement text."},
            },
            "required": ["path", "old_text", "new_text"],
            "additionalProperties": False,
        },
        "strict": True,
    },
    {
        "type": "function",
        "name": "run_command",
        "description": "Execute a shell command inside `work/`. Env vars `$BLENDER`, `$PYTHON`, `$RENDER_TOOL`, `$INPUTS_DIR`, `$WORK_DIR` are pre-set.",
        "parameters": {
            "type": "object",
            "properties": {
                "command": {"type": "string", "description": "Bash command to execute."},
                "timeout_sec": {"type": "integer", "description": "Timeout in seconds (max 600)."},
            },
            "required": ["command", "timeout_sec"],
            "additionalProperties": False,
        },
        "strict": True,
    },
    {
        "type": "function",
        "name": "view_images",
        "description": "Inspect 1 to 4 crisp JPEG/PNG images from `inputs/images/` or `work/` (individual full-resolution training photos or rendered GT|Render comparison boards).",
        "parameters": {
            "type": "object",
            "properties": {
                "paths": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "List of 1 to 4 relative image paths from workspace root.",
                },
                "max_dim": {"type": "integer", "description": "Max image side in pixels (256 to 1600, e.g. 1280 for crisp single photos)."},
            },
            "required": ["paths", "max_dim"],
            "additionalProperties": False,
        },
        "strict": True,
    },
]


def wr(p: Path, obj):
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2) + "\n")
    tmp.replace(p)


def file_sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def encode_image_jpeg_b64(img_path: Path, max_dim: int = 1280) -> str:
    im = Image.open(img_path).convert("RGB")
    if max(im.size) > max_dim:
        im.thumbnail((max_dim, max_dim), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=90)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def build_system_prompt(scene: str, budget_usd: float, n_cams: int, n_labels: int, n_healthy: int, n_suspect: int) -> str:
    return (
        f"You are an autonomous 3D scene reconstruction engineer tasked with completing indoor room `{scene}` "
        f"in Blender 5.2 (`import bpy`) starting from our pre-reconstructed 3D foreground asset scene `inputs/base_foregrounds.blend`, "
        f"and saving the final editable scene to `scene.blend` in your working directory.\n\n"
        f"### Pre-Reconstructed 3D Foreground Library (Start Here)\n"
        f"- `inputs/base_foregrounds.blend`: Starting Blender scene (already configured for Cycles + `AgX`, ZERO legacy shell) containing {n_healthy + n_suspect} pre-reconstructed, posed, textured 3D foreground assets in collections `InHouse_Healthy` ({n_healthy} verified assets) and `InHouse_Suspect` ({n_suspect} assets).\n"
        f"- `inputs/foreground_catalog.json`: Compact catalog of each pre-loaded foreground object (`id`, `label`, `object_name`, `tier`, world-space `bounds`, `size`).\n"
        f"- **How to build on it**: Open `inputs/base_foregrounds.blend` (`bpy.ops.wm.open_mainfile(filepath=\"inputs/base_foregrounds.blend\")`), keep all `InHouse_Healthy` foreground objects intact and unobstructed (do NOT delete, hide, bury inside countertops/walls, or rebuild them; keep `InHouse_Suspect` objects too unless visual inspection shows a clearly flat, blurry, or broken mesh that needs hiding and replacing with crisp editable 3D geometry). Focus your modeling craftsmanship on everything NOT already in `base_foregrounds.blend`: complete watertight room architecture (walls, floor, ceiling, windows/blinds, glass partitions, trim, lighting fixtures), all large furniture/fixtures intentionally left for clean parametric authoring (workbenches/desks, cabinets, open shelves/racks/organizers, carts, curtains/drapes, trusses/gantries, whiteboards, sinks/pipes), rich procedural & programmatic `PIL`/`numpy` PBR textures, physically accurate lighting, and any major missing objects.\n\n"
        f"### Available Read-Only Raw Training Data\n"
        f"- **Metric & segmentation files on disk (`inputs/` inside `work/`)**:\n"
        f"  - `inputs/cameras.json`: {n_cams} calibrated training cameras (`frame, width, height, K, c2w, image_path, depth_path, mask_path`; right-handed metric +Z up room coordinates; `c2w` uses OpenCV camera convention +Z forward, +Y down, so Blender camera matrix is `Matrix(c2w) @ Matrix.Diagonal((1,-1,-1,1))`).\n"
        f"  - `inputs/depth/{{frame}}-z.png`: 16-bit metric depth PNGs (millimeters, `0` = invalid).\n"
        f"  - `inputs/masks/{{frame}}.png`: 16-bit 2D instance masks (`value = instance_id + 1`, `0` = background), paired with `inputs/labels.json` ({n_labels} observed instance labels).\n"
        f"- **Full-resolution training photographs (inspect freely via `view_images` / `list_dir`)**:\n"
        f"  - `inputs/images/{{frame}}.jpg`: all {n_cams} individual full-resolution training photos.\n\n"
        f"### Environment & Tools\n"
        f"- Full native Blender 5.2 (`$BLENDER -b --python-exit-code 1 -P script.py`, has `bpy`, `bmesh`, `numpy`) and external Python (`$PYTHON`, has `numpy`, `PIL`, `scipy` — use `$PYTHON` for data analysis or generating programmatic/procedural 2D PNG textures such as brick/block walls, speckled granite/wood tabletops, patterned carpets, posters/charts, labels, then load them in Blender via `bpy.data.images.load(...)` and pack with `bpy.ops.file.pack_all()`). Save with `bpy.ops.wm.save_as_mainfile(filepath=\"scene.blend\", compress=True)`.\n"
        f"- GPU Cycles training-view render & self-check helper:\n"
        f"  `$PYTHON $RENDER_TOOL scene.blend --frames <spec> --out <dir> --samples 16 --check-depth`\n"
        f"  where `<spec>` accepts any explicit frame IDs from `inputs/cameras.json` (space or comma separated), `uniform:N` (spatially uniform N frames), or `all` (all {n_cams} training frames). Outputs rendered PNGs, worst-first `compare_*.jpg` GT|Render boards, `metrics.json` (per-frame PSNR, `mean_luma_bias`, 5cm depth accuracy & L1), `pbr_audit`, and `inhouse_fg_audit`.\n"
        f"- Use `view_images` to inspect any individual training photos from `inputs/images/` or your rendered comparison images.\n\n"
        f"### Hard Rules\n"
        f"1. **Preserve pre-loaded foreground assets**: Start from `inputs/base_foregrounds.blend`. All {n_healthy} `InHouse_Healthy` objects must remain present, visible (`inhouse_fg_audit.healthy_visible == {n_healthy}`), and geometrically unobstructed.\n"
        f"2. **No depth-slice / point-cloud direct meshing**: Never directly triangulate, voxel-mesh, Poisson-reconstruct, or paste raw depth maps (`inputs/depth/`) or backprojected point clouds into `scene.blend`. Use depth and masks ONLY for measuring dimensions, fitting planes/poses, alignment, and verification.\n"
        f"3. **Real per-object editable 3D geometry + Physical relightable PBR materials (NO raw photo pasting, NO Emission self-lighting hack)**:\n"
        f"   - Model architecture, cabinetry, workbenches, racks, curtains, trusses, furniture, equipment, and fixtures as clean, separately named editable Blender 3D meshes.\n"
        f"   - Use real physical Cycles PBR materials (`Principled BSDF` `Base Color`, `Roughness`, `Metallic`, `Bump/Normal`, `AgX` view transform) lit by real physical Cycles lights (AREA/POINT/SUN + world environment) so the scene is genuinely relightable. **NEVER set `Emission Strength > 0` (or wire `Light Path` into `Emission`) on non-light surfaces** (walls, floors, ceilings, blinds, curtains, counters, cabinets, furniture — only actual light fixtures and active displays/indicators may emit light; `pbr_audit.pass` must be `true` with `view_transform == \"AgX\"`).\n"
        f"   - All normal Blender procedural/programmatic texturing is encouraged: Cycles Shader Node networks, UV unwrapping, decals, and programmatic 2D textures drawn via `PIL`/`numpy` (pack with `bpy.ops.file.pack_all()`). **Do NOT project or paste raw training photographs onto meshes** (raw photos are for visual inspection via `view_images` only).\n"
        f"4. **Stay strictly within `work/` and `inputs/`** (never access external paths or network).\n\n"
        f"### Budget\n"
        f"- Total API budget for this stage: **${budget_usd:.2f}** (every tool response reports exact `spent / limit / remaining`).\n"
        f"- Design your own workflow, modular scripts, textures, lighting, and visual self-verification to achieve the highest possible visual realism and 3D accuracy within **${budget_usd:.2f}**.\n"
        f"- Keep `scene.blend` updated whenever you finish a clean milestone; when finished (or when budget is nearly exhausted), save your final verified, texture-packed `scene.blend` (passing `pbr_audit.pass == true` and `healthy_visible == {n_healthy}`) and respond with a concise summary without calling further tools."
    )


class WorkspaceGuard:
    def __init__(self, work_dir: Path, canonical_inputs_dir: Path):
        self.work_dir = work_dir.resolve()
        self.inputs_dir = canonical_inputs_dir.resolve()

    def _check_forbidden(self, s: str):
        for pat in FORBIDDEN_PATTERNS:
            if re.search(pat, s, flags=re.I):
                raise ValueError(f"Forbidden path/pattern in request: {pat}")

    def resolve_read(self, rel: str) -> Path:
        self._check_forbidden(rel)
        clean_rel = rel.lstrip("/")
        if clean_rel == "inputs" or clean_rel.startswith("inputs/"):
            sub = clean_rel[len("inputs"):].lstrip("/")
            p = (self.inputs_dir / sub).resolve()
            if p == self.inputs_dir or self.inputs_dir in p.parents:
                return p
            raise ValueError(f"Path outside inputs/: {rel}")
        p = (self.work_dir / rel).resolve()
        if p == self.work_dir or self.work_dir in p.parents:
            return p
        if p == self.inputs_dir or self.inputs_dir in p.parents:
            return p
        raise ValueError(f"Path outside workspace/inputs: {rel}")

    def resolve_write(self, rel: str) -> Path:
        self._check_forbidden(rel)
        if rel.startswith("inputs") or "/inputs/" in rel:
            raise ValueError("Cannot write inside read-only inputs/")
        p = (self.work_dir / rel).resolve()
        if not (p == self.work_dir or self.work_dir in p.parents):
            raise ValueError(f"Write path outside work/: {rel}")
        if p == self.inputs_dir or self.inputs_dir in p.parents:
            raise ValueError("Cannot write inside read-only inputs/")
        return p


class MeteredClient:
    def __init__(self, run_dir: Path, limit_usd: D):
        self.run_dir = run_dir
        self.ledger_dir = run_dir / "ledger"
        self.ledger_dir.mkdir(parents=True, exist_ok=True)
        self.limit = limit_usd
        self.session_id = str(uuid.uuid4())
        self.token = None
        self.turn_idx = len(list(self.ledger_dir.glob("turn-*.json")))
        self.spent = self._load_spent("usd")
        self.spent_uncached = self._load_spent("uncached_usd")

    def _load_spent(self, key="usd") -> D:
        tot = D("0")
        for p in sorted(self.ledger_dir.glob("turn-*.json")):
            try:
                d = json.loads(p.read_text())
                tot += D(str(d.get(key, "0")))
            except Exception:
                pass
        return tot

    def remaining(self) -> D:
        return self.limit - self.spent

    def _get_token(self, refresh=False) -> str:
        if self.token is None or refresh:
            self.token = subprocess.check_output(AUTH_CMD, cwd=str(REPO), text=True).strip()
        return self.token

    def call(self, input_items: list, max_output_tokens: int = 14000, effort: str = "medium"):
        self.turn_idx += 1
        rem = self.remaining()
        if rem < D("0.04"):
            raise ValueError(f"Budget exhausted (remaining=${rem:.4f})")

        last_in = 10000
        last_p = self.ledger_dir / f"turn-{self.turn_idx - 1:03d}.json"
        if last_p.is_file():
            try:
                last_in = int(json.loads(last_p.read_text()).get("input_tokens", 10000))
            except Exception:
                pass
        est_in_buf = max(D("0.04"), D(last_in) * RATE_IN_CACHED + D("0.04"))
        if rem <= est_in_buf + D("0.02"):
            raise ValueError(f"Budget exhausted (remaining=${rem:.4f} <= input buffer ${est_in_buf:.4f})")
        safe_out_budget = max(D("0.015"), rem - est_in_buf)
        max_by_budget = int(safe_out_budget / RATE_OUT)
        eff_out_cap = max(400, min(int(max_output_tokens), max_by_budget))

        body = {
            "model": MODEL,
            "input": input_items,
            "tools": TOOLS_SCHEMA,
            "max_output_tokens": eff_out_cap,
            "reasoning": {"effort": effort},
            "service_tier": "default",
            "store": False,
        }
        raw_body = json.dumps(body).encode("utf-8")

        last_exc = None
        res_json = None
        res_hdrs = None
        t0 = time.time()
        for attempt in range(8):
            token = self._get_token(refresh=(attempt > 0))
            headers = {
                "Authorization": "Bearer " + token,
                "Content-Type": "application/json",
                "session-id": self.session_id,
            }
            req = urllib.request.Request(ENDPOINT + "/responses", data=raw_body, headers=headers)
            try:
                with urllib.request.urlopen(req, timeout=480) as resp:
                    res_json = json.load(resp)
                    res_hdrs = dict(resp.headers.items())
                break
            except urllib.error.HTTPError as exc:
                last_exc = exc
                err_txt = ""
                try:
                    err_txt = exc.read().decode("utf-8", errors="replace")[:500]
                except Exception:
                    pass
                print(f"  [API HTTP {exc.code}] attempt {attempt + 1}: {err_txt}", flush=True)
                if exc.code in (401, 403, 408, 429, 500, 502, 503, 504) and attempt < 7:
                    if exc.code in (401, 403):
                        self.session_id = str(uuid.uuid4())
                        time.sleep(2)
                    else:
                        time.sleep(5 * (attempt + 1))
                    continue
                raise
            except (urllib.error.URLError, ConnectionResetError, TimeoutError, OSError) as exc:
                last_exc = exc
                print(f"  [API NET ERR] attempt {attempt + 1}: {exc}", flush=True)
                if attempt < 5:
                    time.sleep(5 * (attempt + 1))
                    continue
                raise
        else:
            raise last_exc

        usage = res_json.get("usage") or {}
        in_tok = int(usage.get("input_tokens") or 0)
        cached_tok = int((usage.get("input_tokens_details") or {}).get("cached_tokens") or 0)
        out_tok = int(usage.get("output_tokens") or 0)
        reas_tok = int((usage.get("output_tokens_details") or {}).get("reasoning_tokens") or 0)
        uncached_in = max(0, in_tok - cached_tok)

        hdr_cost = None
        for k, v in (res_hdrs or {}).items():
            if k.lower() == "x-litellm-response-cost":
                try:
                    dc = D(str(v))
                    if dc > D("0"):
                        hdr_cost = dc
                except Exception:
                    pass
        calc_cost = (D(uncached_in) * RATE_IN_UNCACHED + D(cached_tok) * RATE_IN_CACHED + D(out_tok) * RATE_OUT).quantize(D("0.000001"))
        uncached_equiv = (D(in_tok) * RATE_IN_UNCACHED + D(out_tok) * RATE_OUT).quantize(D("0.000001"))
        cost = hdr_cost if hdr_cost is not None else calc_cost

        self.spent += cost
        self.spent_uncached += uncached_equiv

        receipt = {
            "turn": self.turn_idx,
            "timestamp": time.time(),
            "elapsed_s": round(time.time() - t0, 2),
            "model": res_json.get("model", MODEL),
            "status": res_json.get("status"),
            "response_id": res_json.get("id"),
            "effort": effort,
            "max_output_tokens": eff_out_cap,
            "input_tokens": in_tok,
            "cached_tokens": cached_tok,
            "output_tokens": out_tok,
            "reasoning_tokens": reas_tok,
            "usd": str(cost),
            "uncached_usd": str(uncached_equiv),
            "cum_usd": str(self.spent),
            "rem_usd": str(self.remaining()),
        }
        wr(self.ledger_dir / f"turn-{self.turn_idx:03d}.json", receipt)
        return res_json, receipt


def count_history_images(history: list) -> int:
    return sum(
        1
        for it in history
        if it.get("role") == "user" and isinstance(it.get("content"), list)
        for c in it["content"]
        if c.get("type") == "input_image"
    )


def fold_old_context(history: list, keep_last_n_user_imgs: int = 6, trim_old_outputs: bool = False) -> tuple[int, int]:
    img_msg_indices = []
    for i, item in enumerate(history):
        if item.get("role") == "user" and isinstance(item.get("content"), list):
            if any(c.get("type") == "input_image" for c in item["content"]):
                img_msg_indices.append(i)
    to_fold = img_msg_indices[:-keep_last_n_user_imgs] if len(img_msg_indices) > keep_last_n_user_imgs else []
    folded_imgs = 0
    for idx in to_fold:
        new_content = []
        for c in history[idx]["content"]:
            if c.get("type") == "input_image":
                folded_imgs += 1
            else:
                new_content.append(c)
        new_content.append({"type": "input_text", "text": "[Earlier image pixels unloaded to stay within image quota; re-open via view_images if needed.]"})
        history[idx]["content"] = new_content

    trimmed_outs = 0
    if trim_old_outputs and len(history) > 16:
        cutoff = len(history) - 12
        for i in range(2, cutoff):
            it = history[i]
            if it.get("type") == "function_call_output" and isinstance(it.get("output"), str) and len(it["output"]) > 2400:
                it["output"] = it["output"][:1000] + "\n... [earlier verbose output condensed] ...\n" + it["output"][-800:]
                trimmed_outs += 1
    return folded_imgs, trimmed_outs


def execute_tool(name: str, args: dict, guard: WorkspaceGuard, env: dict):
    try:
        if name == "list_dir":
            p = guard.resolve_read(args["path"])
            if not p.is_dir():
                return f"ERROR: Not a directory: {args['path']}", []
            entries = sorted(p.iterdir(), key=lambda x: (not x.is_dir(), x.name))
            lines = []
            for e in entries[:200]:
                if e.is_dir():
                    lines.append(f"{e.name}/")
                else:
                    sz = e.stat().st_size if e.exists() else 0
                    lines.append(f"{e.name} ({sz} bytes)")
            extra = f"\n... ({len(entries) - 200} more entries)" if len(entries) > 200 else ""
            return "\n".join(lines) + extra, []

        elif name == "read_file":
            p = guard.resolve_read(args["path"])
            if not p.is_file():
                return f"ERROR: File not found: {args['path']}", []
            lines = p.read_text(errors="replace").splitlines()
            s = max(1, int(args["start_line"]))
            e = min(len(lines), max(s, int(args["end_line"])), s + 350)
            body = "\n".join(f"{i}: {lines[i - 1]}" for i in range(s, e + 1))
            if len(body) > 22000:
                body = body[:22000] + "\n... [truncated]"
            return f"File: {args['path']} (lines {s}-{e} of {len(lines)})\n{body}", []

        elif name == "write_file":
            p = guard.resolve_write(args["path"])
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(args["content"], encoding="utf-8")
            n_lines = args["content"].count("\n") + 1
            return f"Wrote {args['path']} ({len(args['content'])} bytes, {n_lines} lines).", []

        elif name == "edit_file":
            p = guard.resolve_write(args["path"])
            if not p.is_file():
                return f"ERROR: File not found: {args['path']}", []
            txt = p.read_text(encoding="utf-8")
            old = args["old_text"]
            cnt = txt.count(old)
            if cnt == 0:
                return f"ERROR: old_text not found in {args['path']}.", []
            if cnt > 1:
                return f"ERROR: old_text matched {cnt} times in {args['path']}; provide more context.", []
            p.write_text(txt.replace(old, args["new_text"], 1), encoding="utf-8")
            return f"Edited {args['path']} successfully.", []

        elif name == "run_command":
            cmd = str(args["command"])
            guard._check_forbidden(cmd)
            tout = max(10, min(600, int(args.get("timeout_sec") or 240)))
            res = subprocess.run(
                ["bash", "-lc", cmd],
                cwd=str(guard.work_dir),
                env=env,
                capture_output=True,
                text=True,
                timeout=tout,
            )
            out = res.stdout or ""
            err = res.stderr or ""
            if len(out) > 10000:
                out = out[:4000] + "\n... [stdout truncated] ...\n" + out[-5000:]
            if len(err) > 5000:
                err = err[:2000] + "\n... [stderr truncated] ...\n" + err[-2500:]
            msg = f"EXIT_CODE={res.returncode}\n"
            if out.strip():
                msg += f"STDOUT:\n{out.strip()}\n"
            if err.strip():
                msg += f"STDERR:\n{err.strip()}\n"
            return msg.strip(), []

        elif name == "view_images":
            paths = args.get("paths") or []
            max_dim = max(256, min(1600, int(args.get("max_dim") or 1280)))
            resolved = []
            errs = []
            for rel in paths[:4]:
                try:
                    p = guard.resolve_read(rel)
                    if not p.is_file():
                        errs.append(f"Not found: {rel}")
                    else:
                        resolved.append((rel, p, max_dim))
                except Exception as exc:
                    errs.append(f"{rel}: {exc}")
            summary = f"Loaded {len(resolved)} crisp image(s): {[x[0] for x in resolved]} (max_dim={max_dim})"
            if errs:
                summary += "\nErrors: " + "; ".join(errs)
            return summary, resolved

        else:
            return f"ERROR: Unknown tool '{name}'", []
    except subprocess.TimeoutExpired:
        return f"ERROR: Command timed out after {args.get('timeout_sec')}s.", []
    except Exception as exc:
        return f"ERROR: {type(exc).__name__}: {exc}", []


def backup_valid_blend(work_dir: Path, run_dir: Path, last_mtime: float) -> float:
    b = work_dir / "scene.blend"
    if b.is_file():
        st = b.stat()
        if st.st_size > 10000 and st.st_mtime > last_mtime:
            with b.open("rb") as f:
                hdr = f.read(7)
            if hdr == b"BLENDER" or hdr[:2] in (b"\x1f\x8b", b"\x28\xb5"):
                shutil.copy2(b, run_dir / "last_valid_scene.blend")
                return st.st_mtime
    return last_mtime


def maybe_snapshot_milestones(
    run_dir: Path,
    work_dir: Path,
    pending_milestones: list[D],
    spent: D,
    spent_uncached: D,
    turn_idx: int,
    force_final: bool = False,
):
    blend = work_dir / "scene.blend"
    if not blend.is_file() or blend.stat().st_size <= 10000:
        blend = run_dir / "last_valid_scene.blend"
    if not blend.is_file() or blend.stat().st_size <= 10000:
        return

    ms_root = run_dir / "milestones"
    ms_root.mkdir(exist_ok=True)
    captured = []
    for m in list(pending_milestones):
        if spent >= m or force_final:
            tag = f"usd{int(m)}" if m == int(m) else f"usd{str(m).replace('.', 'p')}"
            mdir = ms_root / tag
            mdir.mkdir(parents=True, exist_ok=True)
            dst_blend = mdir / "scene.blend"
            shutil.copy2(blend, dst_blend)
            wr(mdir / "meta.json", {
                "milestone_usd": float(m),
                "tag": tag,
                "actual_spent_usd": str(spent),
                "actual_uncached_equiv_usd": str(spent_uncached),
                "turn": turn_idx,
                "timestamp": time.time(),
                "blend_bytes": dst_blend.stat().st_size,
                "blend_sha256": file_sha256(dst_blend),
            })
            captured.append(m)
            print(
                f"  [MILESTONE SNAPSHOT] {tag}: actual_spent=${spent:.3f} (uncached=${spent_uncached:.3f}) "
                f"turn={turn_idx} bytes={dst_blend.stat().st_size}",
                flush=True,
            )
    for m in captured:
        pending_milestones.remove(m)


def run_agent(
    scene: str,
    inputs_root: Path,
    budget_usd: float,
    milestones: list[float],
    gpu: int,
    run_dir: Path,
    max_turns: int,
    smoke: bool,
    min_util: float = 0.88,
):
    inputs_src = (inputs_root / scene).resolve()
    if not (inputs_src / "cameras.json").is_file() or not (inputs_src / "base_foregrounds.blend").is_file():
        raise FileNotFoundError(f"Missing prepared Stage-0 inputs for {scene}: {inputs_src}. Run prepare_hybrid_clean_inputs.py first.")

    cams = json.loads((inputs_src / "cameras.json").read_text())
    labels = json.loads((inputs_src / "labels.json").read_text())
    fg_cat = json.loads((inputs_src / "foreground_catalog.json").read_text())
    n_healthy = int(fg_cat["counts"]["healthy"])
    n_suspect = int(fg_cat["counts"]["suspect"])

    run_dir = run_dir.resolve()
    run_dir.mkdir(parents=True, exist_ok=True)

    lock_f = (run_dir / ".run.lock").open("w")
    try:
        fcntl.flock(lock_f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise RuntimeError(f"Another process holds lock on {run_dir}")

    work_dir = run_dir / "work"
    work_dir.mkdir(exist_ok=True)

    # Expose ONLY non-RGB raw inputs on disk inside work/inputs/ (physically isolating images/ from bash/Python!)
    wi = work_dir / "inputs"
    if wi.is_symlink():
        wi.unlink()
    elif wi.is_dir():
        shutil.rmtree(wi)
    wi.mkdir(parents=True, exist_ok=True)
    for item_name in ("cameras.json", "labels.json", "depth", "masks", "base_foregrounds.blend", "foreground_catalog.json"):
        src_p = inputs_src / item_name
        dst_p = wi / item_name
        if src_p.exists():
            dst_p.symlink_to(src_p, target_is_directory=src_p.is_dir())

    guard = WorkspaceGuard(work_dir, inputs_src)
    client = MeteredClient(run_dir, D(str(budget_usd)))

    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = str(gpu)
    env["BLENDER"] = BLENDER
    env["PYTHON"] = PYTHON
    env["RENDER_TOOL"] = str(RENDER_TOOL)
    env["PURE_SCENE_ID"] = scene
    env["HYBRID_INPUTS_ROOT"] = str(inputs_root.resolve())
    env["INPUTS_DIR"] = str(wi)
    env["WORK_DIR"] = str(work_dir)
    env["NO_PROXY"] = "127.0.0.1,localhost"
    env["LD_LIBRARY_PATH"] = f"{LD_EXTRA}:{env.get('LD_LIBRARY_PATH', '')}"

    sys_prompt = build_system_prompt(scene, budget_usd, len(cams), len(labels), n_healthy, n_suspect)
    pending_milestones = sorted(D(str(m)) for m in milestones if float(m) <= budget_usd + 0.5)

    wr(run_dir / "config.json", {
        "scene": scene,
        "method": "hybrid_clean_universal_stage1",
        "budget_usd": budget_usd,
        "milestones_usd": [float(m) for m in pending_milestones],
        "gpu": gpu,
        "model": MODEL,
        "inputs_dir": str(inputs_src),
        "work_dir": str(work_dir),
        "n_healthy": n_healthy,
        "n_suspect": n_suspect,
        "rate_in_uncached": str(RATE_IN_UNCACHED),
        "rate_in_cached": str(RATE_IN_CACHED),
        "rate_out": str(RATE_OUT),
        "system_prompt": sys_prompt,
    })

    init_text = (
        f"Complete the 3D reconstruction of indoor room `{scene}` into `scene.blend`, starting from `inputs/base_foregrounds.blend` "
        f"({n_healthy} verified healthy + {n_suspect} suspect pre-reconstructed 3D foreground assets, cataloged in `inputs/foreground_catalog.json`).\n"
        f"All {len(cams)} calibrated raw training frames (`cameras.json`, `depth/`, `masks/`, `labels.json`, and `images/`) are also available under `inputs/`.\n"
        f"Total API budget for this stage: ${budget_usd:.2f}. Begin by inspecting `inputs/` and designing your own reconstruction plan."
    )
    if smoke:
        init_text += "\n[SMOKE TEST MODE: save base_foregrounds.blend with 1 simple floor + 1 light as scene.blend, render uniform:2, and stop.]"

    history = [
        {"role": "developer", "content": [{"type": "input_text", "text": sys_prompt}]},
        {"role": "user", "content": [{"type": "input_text", "text": init_text}]},
    ]

    transcript_p = run_dir / "transcript.jsonl"
    last_blend_mtime = 0.0
    final_msg = ""
    stop_reason = "completed"
    low_budget_warned = False
    early_stop_nudges = 0
    min_spend_target = D("0") if smoke else (D(str(budget_usd)) * D(str(min_util)))

    turns_on_session = 0
    cache_locked = False
    cache_rotations = 0
    max_cache_rotations = 8
    locked_miss_streak = 0
    prev_in_tokens = 0
    last_seen_sid = client.session_id

    eff_max_turns = 6 if smoke else max(max_turns, int(budget_usd * 20))
    print(f"[HYBRID-CLEAN-UNIV START] {scene} budget=${budget_usd:.2f} milestones={[float(m) for m in pending_milestones]} GPU={gpu} max_turns={eff_max_turns} -> {run_dir}", flush=True)

    for step in range(1, eff_max_turns + 1):
        rem = client.remaining()
        base_min = D("0.09") if budget_usd <= 1.5 else D("0.18")
        min_rem = max(base_min, D(prev_in_tokens) * RATE_IN_CACHED + D("0.05"))
        if rem < min_rem:
            stop_reason = "budget_exhausted"
            break

        compacted_this_turn = False
        n_cur_imgs = count_history_images(history)
        if step > 1:
            last_rec_p = run_dir / "ledger" / f"turn-{client.turn_idx:03d}.json"
            if last_rec_p.is_file():
                lrec = json.loads(last_rec_p.read_text())
                last_in = int(lrec.get("input_tokens") or 0)
                last_cache = int(lrec.get("cached_tokens") or 0)
                cache_active = cache_locked or (last_in > 0 and last_cache >= 0.40 * last_in)
                probing = (not cache_locked) and (cache_rotations < max_cache_rotations)
                need_img_cap_fold = (n_cur_imgs > 40)
                if need_img_cap_fold or (cache_active and last_in > 175000) or ((not cache_active) and (not probing) and last_in > 16000):
                    n_folded, n_trimmed = fold_old_context(
                        history,
                        keep_last_n_user_imgs=6 if (cache_active or need_img_cap_fold) else 2,
                        trim_old_outputs=(not cache_active and not need_img_cap_fold and last_in > 22000),
                    )
                    if n_folded > 0 or n_trimmed > 0:
                        compacted_this_turn = True
                        print(f"  [{scene}] Compacted context (cache_active={cache_active}, in={last_in}, imgs={n_cur_imgs}): folded_imgs={n_folded}, trimmed_outs={n_trimmed}", flush=True)

        effort = "low" if smoke else "medium"
        turn_max_out = 4000 if step == 1 else 14000
        try:
            res, rec = client.call(history, max_output_tokens=turn_max_out, effort=effort)
        except ValueError as exc:
            if "Budget exhausted" in str(exc):
                stop_reason = "budget_exhausted"
                break
            raise

        if client.session_id != last_seen_sid:
            cache_locked = False
            turns_on_session = 0
            locked_miss_streak = 0
            last_seen_sid = client.session_id
        cur_in = int(rec.get("input_tokens") or 0)
        cur_cache = int(rec.get("cached_tokens") or 0)
        if compacted_this_turn:
            turns_on_session = 1
        else:
            turns_on_session += 1
            if turns_on_session >= 2 and prev_in_tokens >= 2500:
                if cur_cache >= 0.40 * prev_in_tokens:
                    locked_miss_streak = 0
                    if not cache_locked:
                        cache_locked = True
                        print(f"  [{scene}] [CACHE-PROBE] Locked caching slot on t{step:02d} (cache={cur_cache}/{cur_in}, rotations={cache_rotations})", flush=True)
                elif (not cache_locked) and (cache_rotations < max_cache_rotations):
                    cache_rotations += 1
                    client.session_id = str(uuid.uuid4())
                    last_seen_sid = client.session_id
                    turns_on_session = 0
                    print(f"  [{scene}] [CACHE-PROBE] Cache miss on t{step:02d} (cache={cur_cache}/{cur_in}, prev_in={prev_in_tokens}); rotating session_id ({cache_rotations}/{max_cache_rotations})", flush=True)
                elif cache_locked and cur_cache < 0.30 * prev_in_tokens:
                    locked_miss_streak += 1
                    if locked_miss_streak >= 2 and cache_rotations < max_cache_rotations:
                        cache_rotations += 1
                        cache_locked = False
                        locked_miss_streak = 0
                        client.session_id = str(uuid.uuid4())
                        last_seen_sid = client.session_id
                        turns_on_session = 0
                        print(f"  [{scene}] [CACHE-PROBE] Locked slot dropped cache 2x on t{step:02d}; rotating session_id ({cache_rotations}/{max_cache_rotations})", flush=True)
        prev_in_tokens = cur_in

        outputs = res.get("output") or []
        tool_calls = [it for it in outputs if it.get("type") == "function_call"]
        text_msgs = [
            c.get("text", "")
            for it in outputs if it.get("type") == "message"
            for c in (it.get("content") or []) if c.get("type") in ("output_text", "text")
        ]
        assistant_txt = "\n".join(t for t in text_msgs if t).strip()

        for it in outputs:
            itype = it.get("type")
            if itype == "function_call":
                history.append({
                    "type": "function_call",
                    "call_id": it["call_id"],
                    "name": it["name"],
                    "arguments": it["arguments"],
                })
            elif itype == "message":
                txt_parts = [
                    {"type": "output_text", "text": c.get("text", "")}
                    for c in (it.get("content") or []) if c.get("type") in ("output_text", "text") and c.get("text")
                ]
                if txt_parts:
                    history.append({"role": "assistant", "content": txt_parts})

        tc_names = [tc["name"] for tc in tool_calls]
        print(
            f"  [{scene}_s1] t{step:03d} status={rec['status']} "
            f"in={rec['input_tokens']}(cache={rec['cached_tokens']}) out={rec['output_tokens']}(reas={rec['reasoning_tokens']}) "
            f"cost=${D(rec['usd']):.4f} cum=${client.spent:.2f}/{budget_usd:.2f} rem=${client.remaining():.2f} tools={tc_names}",
            flush=True,
        )

        with transcript_p.open("a", encoding="utf-8") as tf:
            tf.write(json.dumps({
                "step": step,
                "receipt": rec,
                "assistant_text": assistant_txt[:2000],
                "tool_calls": [{"name": tc["name"], "args": tc["arguments"][:600]} for tc in tool_calls],
            }) + "\n")

        if rec["status"] == "incomplete" and not tool_calls:
            history.append({
                "role": "user",
                "content": [{"type": "input_text", "text": f"Previous output hit max_output_tokens. Continue via smaller modular writes. [Budget: spent=${client.spent:.2f} / ${budget_usd:.2f}, rem=${client.remaining():.2f}]"}],
            })
            continue

        if not tool_calls:
            final_msg = assistant_txt
            if not (work_dir / "scene.blend").is_file() and client.remaining() > D("0.30"):
                history.append({
                    "role": "user",
                    "content": [{"type": "input_text", "text": f"`scene.blend` does not exist yet. Build and save a verified `scene.blend` before finishing. [Budget: rem=${client.remaining():.2f}]"}],
                })
                continue
            if (not smoke) and client.spent < min_spend_target and client.remaining() > D("0.45") and early_stop_nudges < 12:
                early_stop_nudges += 1
                pct_used = float(client.spent / client.limit * 100) if client.limit > 0 else 100.0
                print(f"  [{scene}_s1] [MIN-UTIL NUDGE {early_stop_nudges}/12] Blocked premature stop at ${client.spent:.2f}/${budget_usd:.2f} ({pct_used:.1f}% < {min_util*100:.0f}%)", flush=True)
                history.append({
                    "role": "user",
                    "content": [{"type": "input_text", "text": (
                        f"You stopped early at ${client.spent:.2f} / ${budget_usd:.2f} ({pct_used:.1f}% used, ${client.remaining():.2f} remaining). "
                        f"For a fair budget-scaling comparison, do NOT stop before productively investing at least ~{int(min_util * 100)}% of the budget (${min_spend_target:.2f}). "
                        f"Run a broad training-view audit (`$PYTHON $RENDER_TOOL scene.blend --frames uniform:24 --out verify_audit_{early_stop_nudges} --samples 16 --check-depth`), "
                        f"inspect the worst-PSNR comparison boards via `view_images`, and keep improving geometry accuracy, missing objects, textures, alignment, and physical lighting/PBR quality."
                    )}],
                })
                continue
            stop_reason = "agent_finished"
            break

        attached_imgs = []
        for tc in tool_calls:
            try:
                targs = json.loads(tc["arguments"])
            except Exception as exc:
                out_str, imgs = f"ERROR parsing tool JSON arguments: {exc}", []
            else:
                out_str, imgs = execute_tool(tc["name"], targs, guard, env)
            attached_imgs.extend(imgs)
            last_blend_mtime = backup_valid_blend(work_dir, run_dir, last_blend_mtime)
            maybe_snapshot_milestones(
                run_dir, work_dir, pending_milestones, client.spent, client.spent_uncached, client.turn_idx, force_final=False
            )
            rem_now = client.remaining()
            pct = float(client.spent / client.limit * 100) if client.limit > 0 else 100.0
            budget_line = f"\n[Budget: spent=${client.spent:.3f} / ${budget_usd:.2f} ({pct:.1f}%) | remaining=${rem_now:.3f}]"
            warn_thresh = max(D("0.22"), client.limit * D("0.20")) if budget_usd <= 1.5 else max(D("0.55"), client.limit * D("0.08"))
            if not low_budget_warned and rem_now <= warn_thresh:
                low_budget_warned = True
                budget_line += "\n[LOW BUDGET NOTICE: Wrap up final refinements, verify `pbr_audit.pass == true` and `healthy_visible`, pack textures (`bpy.ops.file.pack_all()`), save your verified `scene.blend`, and finish cleanly.]"
            history.append({
                "type": "function_call_output",
                "call_id": tc["call_id"],
                "output": out_str + budget_line,
            })

        if attached_imgs:
            img_content = [{"type": "input_text", "text": f"Requested images ({[x[0] for x in attached_imgs]}):"}]
            for rel, ip, mdim in attached_imgs[:4]:
                img_content.append({"type": "input_text", "text": f"Image: {rel}"})
                img_content.append({
                    "type": "input_image",
                    "detail": "high",
                    "image_url": "data:image/jpeg;base64," + encode_image_jpeg_b64(ip, max_dim=mdim),
                })
            history.append({"role": "user", "content": img_content})
    else:
        stop_reason = "max_turns"

    last_blend_mtime = backup_valid_blend(work_dir, run_dir, last_blend_mtime)
    final_blend = work_dir / "scene.blend"
    if not final_blend.is_file() and (run_dir / "last_valid_scene.blend").is_file():
        shutil.copy2(run_dir / "last_valid_scene.blend", final_blend)

    maybe_snapshot_milestones(
        run_dir, work_dir, pending_milestones, client.spent, client.spent_uncached, client.turn_idx, force_final=True
    )

    summary = {
        "scene": scene,
        "method": "hybrid_clean_universal_stage1",
        "budget_usd": budget_usd,
        "spent_usd": str(client.spent),
        "spent_uncached_equiv_usd": str(client.spent_uncached),
        "remaining_usd": str(client.remaining()),
        "turns": client.turn_idx,
        "stop_reason": stop_reason,
        "final_blend": str(final_blend) if final_blend.is_file() else None,
        "final_blend_bytes": final_blend.stat().st_size if final_blend.is_file() else 0,
        "milestones_captured": sorted(p.name for p in (run_dir / "milestones").glob("usd*")) if (run_dir / "milestones").is_dir() else [],
        "final_message": final_msg[:3000],
    }
    wr(run_dir / "summary.json", summary)
    print(
        f"[HYBRID-CLEAN-UNIV STAGE1 DONE] {scene}: spent=${client.spent:.3f} (uncached=${client.spent_uncached:.3f}) "
        f"turns={client.turn_idx} reason={stop_reason} milestones={summary['milestones_captured']}",
        flush=True,
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", required=True)
    ap.add_argument("--inputs-root", type=Path, required=True)
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--budget", type=float, default=9.2)
    ap.add_argument("--milestones", type=str, default="1,3,5,9.2")
    ap.add_argument("--gpu", type=int, default=1)
    ap.add_argument("--max-turns", type=int, default=260)
    ap.add_argument("--min-util", type=float, default=0.88, help="Minimum fraction of Stage-1 budget to invest before allowing agent_finished.")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    ms = [float(x.strip()) for x in args.milestones.split(",") if x.strip()]
    run_agent(args.scene, args.inputs_root, args.budget, ms, args.gpu, args.run_dir, args.max_turns, args.smoke, args.min_util)
