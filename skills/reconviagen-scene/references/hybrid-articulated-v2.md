# Unified Flagship Profile: `hybrid-articulated-v2`

Location: `skills/reconviagen-scene/profiles/hybrid-articulated-v2/`

## One-Command Usage

```bash
python -u \
  skills/reconviagen-scene/profiles/hybrid-articulated-v2/run_unified_hybrid.py \
  --scene <SCENE_ID> \
  --gpu 0 --rescue-gpus 0,1,2 \
  --budget 1.00 \
  --run-stage-d
```

### Default Flags & Toggles
- **Articulated Routing**: ON by default (`--no-articulated` disables Stage 0.5 for static-only hybrid).
- **Budget-Adaptive `--major-only`**: auto-enabled when `--budget <= 1.50` (routes cabinets, wardrobes, nightstands, fridges, microwaves, ovens, dishwashers, doors, windows; keeps small laptops/bins in Track A). Pass `--all-articulated` to include minor hinged props at low budgets.
- **0.6 mm Quadric Decimation + Semantic PBR**: ON by default (`--no-decimate` keeps raw meshes). Uses 8-worker parallel Open3D QEM (`42k / 26k / 14k` tris by object extent) + `cKDTree` vertex color transfer (`~0.3–0.6 mm` error, `26×–37×` smaller `.blend`, `~3.9×` faster Cycles, `43.6 dB` visual fidelity).
- **v2.1 `$0`-API Missing Small-Object Rescue + Multi-View Delighting Bake**: ON by default (`--no-rescue-v2` skips).
- **Stage D Color Calibration**: opt-in via `--run-stage-d` (`$0` API).

## Hard Invariants
1. **Zero Chair / Binder / Frame False Positives**: `HARD_NON_ART_RE` + word-boundary `HIGH_ART_RE` strictly exclude chairs, stools, sofas, beds, binders, door/window frames, and curved appliances before Stage 0.5 VLM routing.
2. **Exact Physical Dimensions (No Paper-Thin Cabinets or Bloated AABBs)**:
   - 40-frame `p2–p98` outlier-trimmed point clouds from training RGB-D masks.
   - Wall-backed architectural fixtures (`cabinet`, `wardrobe`, `door`, `window`, `refrigerator`, `oven`, `dishwasher`) snap to Manhattan room wall axes (`0° / 90°`) so partial corner clouds never skew diagonally.
   - Floor-standing fixtures snap cleanly to observed `z_floor`, and shallow front-face-only cabinet observations (`depth < 0.30 m`) extend along `-front_normal` to the observed room wall (`0.35–0.62 m`).
3. **Real Joint Verification**: Every run actuates all declared joints in `work/articulated_joints.json` to 65% open, saves `articulation_proof/scene_opened_65pct.blend`, and renders `GT | Closed 0% | Opened 65%` proof boards.
4. **Resilient API Wrapper**: Gracefully skips any single photo rejected by upstream content moderation and rotates `session-id` on 180s socket timeouts without losing progress.
