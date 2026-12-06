# Universal Hybrid Budget Scaling (`B >= $3.00`)

For any prepared Hybrid v8 indoor room at a per-room API ceiling `B >= $3.00`, create a fresh output directory and ledger per budget tier. Start strictly from shared calibrated training observations (`inputs/`) and neutral Stage-2 SAM3D foregrounds (`material_inputs/base_foregrounds.blend`). Author shell, lighting, furniture, prominent large-object assemblies, and procedural PBR materials independently inside each run. Cross-budget scenes, scripts, layers, and receipts are strictly reserved for post-seal evaluation. Keep `< $3.00` (including the `$1.00` workflow) on its original entry point unchanged.

## Entry Point & Pre-Installed `$0`-API Local Tools

Run on the shared host with `reconscenenet` Python from `/root/csz/yingbo/reconviagen-scene/scannetpp_demo/formal-v6/hybrid_agent_v8/tools`:

```bash
# If Hybrid v8 inputs are not yet prepared for <SCENE>, build them once ($0 API):
/root/miniconda3/envs/reconscenenet/bin/python prepare_hybrid_inputs.py <SCENE>

# Run budget-scaled reconstruction & blind post-seal evaluation:
/root/miniconda3/envs/reconscenenet/bin/python run_hybrid_v8_agent.py <SCENE> --budget <B> --gpu <GPU> --out-dir <NEW_ROOT>
/root/miniconda3/envs/reconscenenet/bin/python eval_hybrid_v8.py <NEW_ROOT>/<SCENE>_usd<B> --gpu <GPU>
```

Before Turn 1 (`$0` API spend), the runner automatically prepares four universal, scene-agnostic inputs inside `work/zones/`:
1. **`zones/plan.json` & `zones/zone_*_*.jpg`**: 6 spatial sub-zones with disjoint authoring `train` cameras and fixed `witness` cameras (`4` per zone across all budgets).
2. **`zones/foreground_views.json`**: per-instance angularly diverse `fit` views and reserved `witness` close-ups for SAM3D foregrounds.
3. **`zones/survey_summary.json`**: pre-extracted wall/floor/ceiling plane peaks, `z_floor_m` / `z_ceiling_m`, and exact per-zone anchor bounds, OBB yaws, and training interior colour swatches (eliminates Turn 1 exploratory bash scripts).
4. **`zones/hero_queue.json`, `zones/hero_crops/hero_<ID>.jpg`, & `$0` Local SAM3D Rescue (`rescue_prominent_sam3d.py`)**:
   - Automatically ranks **all non-shell objects across the room** by observed screen-pixel share (`screen_pixel_share`) and multi-view coverage.
   - Automatically runs **full-resolution multi-pair `n032000_s020000` 3-seed local rescue + cross-view free-space mask cleaning + bounded `<= 3.5 cm` surface alignment** on prominent non-planar `broken_hidden` / low-`F@2cm` `suspect` foregrounds. Any rescued mesh that beats the baseline on held-out training selection views (`iou >= 0.62, depth2 >= 0.35, free >= 0.72`) is pre-installed into `material_inputs/base_foregrounds.blend` (pinned by `native_generation_receipt.json` SHA-256) so Astra preserves the crisp native 3D body instead of replacing it with coarse boxes.

Inside `work/`, use the five pre-wired synchronous local tools (`$0` API spend):
- **Zone build**: `$BLENDER -b material_inputs/base_foregrounds.blend --disable-autoexec --python-exit-code 1 -P "$HYBRID_ZONE_BUILD" -- candidate.blend` (add `--through zone_N` for incremental checks; automatically re-attaches verified foreground detail layers).
- **1-Command Photometric & Foreground Detail Calibration**: `$PYTHON "$HYBRID_CALIB_TOOL" candidate.blend --out calibrated.blend` — fits bounded `[0.68, 1.42]` scalar RGB gains on aligned opaque Astra procedural materials using authoring `train` views (`0` image textures added; preserves 100% of procedural grain/bump/roughness nodes) AND runs witness-gated multi-view vertex albedo baking on top `inhouse/` SAM3D foregrounds.
- **Depth Ray-Blocker Cleanup**: `$PYTHON "$HYBRID_CLEAN_TOOL" calibrated.blend cleaned.blend` — removes false ray-blocking geometry backed by `>= 3`-view training laser depth evidence.
- **Prominent Large-Object Close-Up A/B Check**: `$PYTHON "$HYBRID_HERO_TOOL" eval cleaned.blend --id <ID> --out checks/hero_<ID>` — renders `[DSLR | Before | After]` close-ups on that object's witness views and checks physical support/mount contact (`support_gap_m`).
- **Full-Room & Regional Promotion Gate**: `$PYTHON "$HYBRID_CHECK_TOOL" cleaned.blend --mode full48 --out checks/pass_N --promote` — evaluates `full48` composite (`0.65 * mean_psnr + 0.35 * difficult_tile_psnr`), 6-zone regional witness guards, and `room_error_budget` surface error shares.

## How Budget Scales Scope & Track A vs Track B Division of Labor

Every non-shell instance is automatically classified (`$0` API) in `zones/hero_queue.json` using observed 3D non-planarity / 3D surface relief and training RGB texture gradient energy:
- **Track A (`track_a_recon_texture` — In-House 3D Recon + Multi-View Texture Projection, `$0` API)**: All **Type I** complex/articulated/organic bodies & 3D-relief/high-texture boards (robots, robot arms, CNC/machines, ergonomic chairs, 3D relief wooden panels, notice/electrical panels, cluttered organizers) at EVERY budget, plus **Type III** boxy equipment (`server rack`, `rolling cart`, `tool cart`, `support structure`) at low/mid budgets (`B <= $6`). Stage-0 `$0` local rescue + contact grounding + prioritized multi-view texture baking (`$HYBRID_CALIB_TOOL`) handle these at `$0` API. **NEVER hide or rebuild Track-A bodies with blocky primitives** — add only missing external stands/slings/mounts when needed!
- **Track B (`track_b_astra_parametric` / `track_b_selective_frame_upgrade` — Astra Native Blender PBR + Lighting)**: All **Type II** rectilinear architecture, continuous heightfield floor/ceiling, daylit windows/blinds, lights, scaffolds/trusses, desks, tables, cabinets, ducts, and heaters; at high budgets (`B >= $10`), selectively upgrades high-error (`depth@2cm < 0.40`) **Type III** rigid equipment frames while keeping internal complexity.

Higher budget ceilings `B` buy **broader Track-B structural coverage, richer procedural architectural finishes, and more prominent Track-B / Type-III objects upgraded across the entire room** — NEVER endless micro-polishing on one asset:

| Ceiling (`B`, USD) | Track A (`$0` API rescue + prioritized multi-view texture) | Track B (Astra API focus) | Per-object API cap (`min($1.60, max($0.32, 0.085 B))`) |
| :--- | :--- | :--- | :--- |
| `$3` | Rescue top `4` Type I/III + Stage-0 contact grounding + OCIO exposure/surface calibration + multi-view texture bake | 100% focused on watertight continuous shell, lighting, & uninstalled major Type II furniture | `<= $0.32`, max `2` attempts |
| `> $3 – $5` | Rescue top `7` Type I/III + Stage-0 contact grounding + prioritized multi-view texture bake (`36` objs) | ~55% shell/heightfield/daylight/lights + ~30% top `4–6` Track-B large objects & Track-A supports + ~15% worst-view polish | `<= $0.43` at `$5`, max `2` attempts |
| `> $5 – $10` | Rescue top `8` Type I/III + expanded multi-view texture bake (`40+` objs) | Full 6-zone Track-B craft + selective rigid-frame upgrades on high-error (`f2<0.40`) Type III equipment | `<= $0.85` at `$10`, max `2` attempts |
| `> $10` (incl. `$20`) | Full Track-A protection on all Type I bodies (zero blocky rewrites!) | Remaining Type III frames, secondary furniture/MEP, programmatic PIL signage, local lighting polish; stop early on `< 0.06` plateau | `<= $1.60` at `$20`, max `2` attempts |

Follow a disciplined 3-stage workflow and **stop as soon as the scene looks visually clean and converged**:

1. **Stage 1 — Complete Zonal Room + Tier-Planned Prominent Objects (`<= 35%–45%` of `B`)**:
   - Read `zones/survey_summary.json` and `zones/hero_queue.json` directly (`read_file`), and inspect `zones/zone_*_1.jpg` plus top `zones/hero_crops/hero_*.jpg` in compact batches (`view_images`).
   - Author `model/shell.py` (calibrated room planes, window/door openings, zoned floor/wall/ceiling procedural PBR shaders using Noise/Wave/Voronoi/Bump, and physical Cycles lights) and `model/zone_1.py .. zone_6.py` (each anchor owned once).
   - For **Astra-owned prominent large objects** in `zones/hero_queue.json` (desks/workbenches, curtains/blinds, server racks, storage cabinets, overhead gantries/trusses, lab/CNC machines, organizers, dividers, ceiling light louvres), build multi-part beveled editable 3D geometry with distinct per-part PBR materials (e.g. dark cabinet interiors vs doors, table frames/legs/cable trays, slat/pleat geometry, surface relief).
   - For **SAM3D prominent foregrounds** (`InHouse_Healthy`, `InHouse_Suspect`, and `rescued_installed_ids`), **keep high-IoU native SAM3D bodies visible**, verify exact floor/tabletop/mount/suspension contact (`support_gap_m <= 3 cm` or physical overhead slings/stands connected at both ends), and author only missing thin structural attachments or corroborate sub-parts when `compare_hero_<ID>.jpg` + witness metrics improve.
   - **Continuous Observed Floor & Ceiling Surfaces**: Real indoor floors and ceilings have 1–3 cm spatial camber/tilt and multiple surface zones. Fit a single continuous non-overlapping heightfield mesh interpolated from the observed floor/ceiling point clouds (`inputs/obs_clouds/<ID>.npy`) with shared boundary vertices across material zones — **never** stack raised overlapping floor/mat `box` slabs (`> 5 mm`), which cause massive ray-blocking depth losses.
   - **Daylit Windows & Louvered/Translucent Coverings**: Where training photos show bright exterior daylight entering through blinds/curtains, place bright sky glazing (`Emission Strength >= 4.5–6.0`) + inward `AREA` daylight bounce lights behind angled vertical louvers or translucent curtain geometry — **never** seal daylit windows with dark opaque solid boxes.
   - **360° Orbit & All-Sided 3D Integrity**: Because scenes are evaluated both on held-out DSLR views and in 360° evolving orbit walkthrough videos, author closed, 360°-consistent 3D geometry on every prominent assembly (never single-sided front billboards or hollow missing backs; when `sibling_ids_same_class` is listed in `hero_queue.json`, reuse one clean parametric builder across all sibling instances of that class!). Keep Stage-2 native colours on unobserved rear faces of SAM3D foregrounds.
   - Run `$HYBRID_ZONE_BUILD` -> `$HYBRID_CALIB_TOOL` -> `$HYBRID_CLEAN_TOOL` -> `$HYBRID_CHECK_TOOL --mode full48 --promote` to lock in a calibrated, non-regressing baseline early.

2. **Stage 2 — Targeted Whole-Room & Prominent-Object Refinement (Strictly ROI-Ordered)**:
   - Inspect `checks/pass1/compare_worst_01.jpg`, `report.json['room_error_budget']`, `top_missing_geometry_anchors`, and `top_ray_blocking_objects`.
   - Fix genuine high-impact visual defects in descending order of full-room `error_share` and `zones/hero_queue.json` rank: trim ray-blocking slabs/partitions, uncover any `buried_healthy` foreground, refine large surfaces (`floor`, `desk`, `curtain`, `ceiling`, `cabinet`), and upgrade untouched prominent large objects (verifying close-ups via `$HYBRID_HERO_TOOL eval`). An "attempt" on a prominent object means one rebuild + `$HYBRID_HERO_TOOL eval` / `full48` check cycle targeting that object.
   - Re-run `$HYBRID_CALIB_TOOL` -> `$HYBRID_CLEAN_TOOL` -> `$HYBRID_CHECK_TOOL --mode full48 --promote` after meaningful batches rather than micro-checking single-line edits.

3. **Stage 3 — Convergence-First Early Stopping ("Looks Clean -> Stop Immediately")**:
   - **Budget `B` is a ceiling, NOT a spend target.** Do NOT invent micro-edits just to consume remaining dollars.
   - **Once the calibrated full room and the tier's top prominent objects in `zones/hero_queue.json` have been built and checked without glaring boxy/floating defects**, **STOP immediately and conclude cleanly** as soon as:
     - Same-camera boards (`compare_worst_01.jpg`) and top prominent object crops show clean 360°-consistent geometry, grounded/connected supports, and balanced procedural PBR lighting/materials with zero `buried_healthy` or `missing_healthy` warnings; **OR**
     - Two consecutive `full48 --promote` checks gain `< 0.06` composite points (diminishing returns).
   - Keep diagnostic `.blend` files inside `work/checks/`; keep only complete release candidates at top-level `work/*.blend`.

## Material & Texture Ownership Rules

- **Astra surfaces & furniture**: 100% native procedural Cycles shader nodes (`Principled BSDF` + procedural Noise/Wave/Voronoi/ColorRamp/Bump + bounded authoring-view scalar RGB calibration from `$HYBRID_CALIB_TOOL`) or documented programmatic 2D artwork recorded in `work/authored_textures.json` (`sha256 -> {script, script_sha256}`). **Never project raw DSLR photographs onto desks, floors, walls, or furniture.**
- **SAM3D `inhouse/` foregrounds**: preserve Stage-2 native vertex colours by default; replace a vertex colour layer (`colorproj/layers/<ID>.npz`) ONLY when `$HYBRID_CALIB_TOOL` / `$HYBRID_FG_DETAIL compare` confirms `accept_detail` across `>= 2` disjoint training witnesses (`>= 64` interior depth-matched pixels, both RGB MSE and luminance-edge MAE improved, no witness `> 10%` worse).

## Red Flags — Prohibited Budget-Wasting Anti-Patterns

| Anti-Pattern / Rationalization | Mandatory Rule |
| :--- | :--- |
| Spending `> 8.5%` of `B` or `> 2` attempts obsessing over a single hero object (e.g. micro-wires on one robot/machine) | **STOP on that object immediately.** Cap every single object at `<= min($1.60, 0.085 B)` and `<= 2` attempts; rotate across all prominent room objects and large surfaces. |
| Continuing to tweak after visual boards look clean or `full48` gains `< 0.06` because `"budget remains"` | **STOP immediately.** Unspent ceiling is a success, never a reason to churn micro-edits that risk regional regressions. |
| Running `nohup ... &` + `while ... sleep` polling loops or `cat` on internal tool `.py` scripts | **Forbidden (blocked by runner).** Execute synchronous commands (`timeout_sec=540`) and call `$HYBRID_CALIB_TOOL` / `$HYBRID_HERO_TOOL` / `$HYBRID_CHECK_TOOL` directly. |
| Hiding a rescued or healthy high-IoU SAM3D foreground and replacing it with boxy primitives | **Forbidden.** Keep high-IoU SAM3D bodies visible; add only physical supports, slings, stands, or verified missing attachments. |
