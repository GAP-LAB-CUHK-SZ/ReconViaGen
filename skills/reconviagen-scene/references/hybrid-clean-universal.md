# Unified Universal Hybrid Clean Scaling (`hybrid-clean-universal`, Any Scene × Any Budget `$0.50 .. $20+`)

This profile fuses the verified strengths of **Clean Pure Astra / Hybrid Clean** (zero-hint native Blender 5.2 + programmatic `PIL`/`numpy` PBR textures + crisp raw single-image viewing + strict `AgX` / zero non-light emissive audit), **Universal Track A vs Track B Large-Object & Contact Gating** (zero lumpy cloth boulders, zero lens-blocking oversized racks, automatic Stage-0 physical contact grounding), and **Budget- & Room-Area-Adaptive VLM → SAM3 → `n032000_s020000` Missing Small-Object Rescue**.

All earlier profiles (`profiles/native-scaling/`, `references/hybrid-native-scaling.md`, frozen `$1` baselines) remain completely untouched.

---

## Single Entrypoint (Zero Scene / Budget Hardcoding)

```bash
/root/miniconda3/envs/reconscenenet/bin/python \
  skills/scannetpp-room-reconstruction/profiles/hybrid-clean-universal/run_universal_hybrid.py \
  --scene <SCENE_ID> \
  --budget <B_USD> \
  --milestones 1,3,5,10 \
  --gpu <GPU_ID> \
  --rescue-gpus <G1,G2,G3> \
  --out-root outputs/hybrid_clean_universal_v1 \
  --eval-official
```

---

## Continuous 4-Stage Architecture

| Stage | Module | API Budget | Scene-Agnostic Guarantees |
|---|---|---:|---|
| **Stage 0** | `prepare_hybrid_clean_inputs.py` | `$0` | Links clean raw training data (`cameras.json`, `labels.json`, `images/`, `depth/`, `masks/`). Filters pre-reconstructed foregrounds with: (1) **Camera Near-Field Occlusion Guard** (`< 0.28 m` frustum intrusion rejected), (2) **Severe Mesh Bloat Guard** (`mesh / obs > 1.42x` rejected), (3) **Universal Track A vs Track B Gate** (large cloth/curtain sheets `>= 0.80 m` and open-frame shelves/organizers/racks/carts/desks/trusses `>= 0.90 m` handed cleanly to Astra; verified complex heroes like robots/arms/CNC/printers + clean small/medium objects kept in `InHouse_Healthy` / `InHouse_Suspect`), and (4) **Stage-0 Physical Contact Grounding** (`|dz| <= 0.10 m`, preserving suspended/wall objects). Builds clean `base_foregrounds.blend` (Cycles + `AgX`, zero legacy `$1` shell) and passes `static_gate_audit.json`. |
| **Stage 1** | `run_hybrid_clean.py` | `~90–94% B` | **100% unified with Clean Pure Astra**: zero-hint minimal prompt, physical disk isolation of `images/` from bash/Python, crisp single-image `view_images` (`max_dim <= 1600`, zero contact sheets), native Blender 5.2 + programmatic `PIL`/`numpy` textures (`bpy.ops.file.pack_all()`), strict `AgX` + `non_light_emissive_count == 0` PBR audit + `inhouse_fg_audit` protection, and continuous single-trajectory milestone snapshots (`milestones/usd*/scene.blend` + `meta.json`). |
| **Stage 2** | `vlm_rescue_missing.py` | `~6–10% B` (capped) | Auto-scales FPS discovery views per round (`clip(round(3.5 + area/45), 4, 6)`) and round count (`0–2` by budget `B`). Strictly training views only → VLM Real-vs-Render missing-object discovery → SAM3 multi-view tight segmentation + strict size gate (`0.035–0.95 m`) + duplicate suppression → 3-seed (`17, 83, 137`) Stage 1 + Stage 2 + **`n032000_s020000`** pose regression → Witness gate (`iou >= 0.32, rgb >= 0.45`) + camera clearance check → clean injection into `InHouse_Rescued` (auto-hiding overlapping crude non-healthy blocks `<= 1.05 m`). Stops early if a round passes `< 2` objects. |
| **Stage 3** | `calibrate_hybrid_clean.py` | `$0` | Strict relighting-pure physical PBR calibration on disjoint training fit (12) + val (8) views (zero holdout access): strips any accidental non-light emissive, fits exact PyOpenColorIO `AgX` exposure, fits damped per-material scalar linear RGB gains (`[0.58, 1.75]`, preserving 100% of Astra's procedural & `PIL` textures via scalar `Multiply` nodes), and promotes the highest disjoint training-val PBR-passing blend to `final_calibrated.blend`. |
| **Stage 3b** | `prune_rescued_roi.py` | `$0` | **Zero-leakage per-object training-view local ROI Cycles PSNR pruning**: renders each rescued object's top 3 strictly-training views under final calibrated lighting (`with_all` vs `without_all`), measures exact local projected-ROI PSNR delta (`WITH - WITHOUT`), automatically prunes any rescued object that hurts local shading (`delta <= 0.0 dB`), and restores any auto-replaced non-healthy mesh (`replaced_map.json`), outputting `final_pruned.blend` + `prune_summary.json`. |

---

## Hard Anti-Cheat & Compliance Invariants
- **Zero GT-3D / Holdout Leakage**: `FORBIDDEN_PATTERNS` blocks `/scans/`, `mesh_aligned`, `segments*.json`, `official.json`, `select.json`, `tune.json`, `eval_sets`, `/truth/`, and external user directories.
- **Zero Raw Photo Pasting**: `images/` is physically omitted from `work/inputs/` during Stage 1; Stage 3 uses scalar material gains only.
- **Strict Relightable PBR**: `view_transform == "AgX"` and `non_light_emissive_count == 0` audited at Stage 0, Stage 1, Stage 3, and post-seal Official Eval.
- **Strict Combined Budget Cap & Fair Scaling Utilization**: `Stage 1 spend + Stage 2 spend <= B` enforced automatically by `run_universal_hybrid.py`, while `--min-util 0.88` (symmetrically matched in `run_pure_astra_clean.py`) prevents premature `agent_finished` exits before `>= 88%` of `B` is productively invested, ensuring apples-to-apples budget-scaling comparisons (`$1 / $3 / $5 / $10 / $20`).
