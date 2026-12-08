# ReconViaGen-Agent: Whole-Scene Editable 3D Reconstruction via Multi-View Generation & Agentic Refinement

<div align="center">

[![Website](https://raw.githubusercontent.com/prs-eth/Marigold/main/doc/badges/badge-website.svg)](https://jiahao620.github.io/reconviagen)
[![Paper](https://img.shields.io/badge/arXiv-PDF-b31b1b)](https://arxiv.org/abs/2510.23306)
[![Hugging Face Space](https://img.shields.io/badge/🤗%20Hugging%20Face%20-Space-yellow)](https://huggingface.co/spaces/Stable-X/ReconViaGen)

</div>

This branch (`reconviagen-agent`) releases the complete **training**, **multi-view foreground inference**, **AHA3D Lite + MARCO gravity-locked registration & post-processing**, and **agentic whole-scene reconstruction skill (`reconviagen-scene`, combining in-house 3D foreground generation with metered Astra / Blender authoring)** for GT-3D-free editable indoor 3D scene reconstruction.

---

## Method Overview

ReconViaGen-Agent decomposes indoor 3D scene reconstruction from calibrated multi-view RGB-D captures (ScanNet++, Ropedia-Xperience-2, or custom calibrated RGB-D scenes; see [`INPUT_SPEC.md`](INPUT_SPEC.md)) into four clean stages:

1. **Multi-View Foreground Shape + Soft-Dice 3D Pose Model (`train_mv_sam3d_ss_lora.py`, `sam3d_objects/`)**
   - Built on SAM-3D-Objects Sparse Structure DiT with rank-128 LoRA, shared scale-shift-invariant pointmap normalization (`ssi_shared`), and wide-baseline 2-view conditioning (`>= 15°`).
   - Single-step native pose regression (`pose_regression.py`, `pose_task_loss.py`) trained with a differentiable 64³ **3D Soft-Dice voxel alignment loss** (`pose_voxel_dice.py`) and pose EMA (`pose_ema.py`) across a 6-source indoor dataset mix (HyperSim, LASA1M, RealSee3D, MARCO, HyperScene, and extra LASA1M cohorts).
2. **Multi-Seed Foreground Inference & Stage-2 SLAT Decoding (`inference/`, `third_party/mv_sam3d/`)**
   - Generates 3-seed (`17 / 83 / 137`) Stage-1 sparse structures (`inference/cache.py`), decodes high-resolution textured meshes via two-view multidiffusion SLAT (`inference/decode.py` + `third_party/mv_sam3d/`), and predicts native 9-DoF poses (`skills/reconviagen-scene/scripts/native_pose.py`, `inference/run_foreground_3seed.py`).
3. **AHA3D Lite + MARCO Gravity-Locked Alignment & Post-Processing (`alignment/`, `skills/reconviagen-scene/scripts/`)**
   - **AHA3D Lite (`alignment/aha3d_lite/`)**: discrete-axis gravity-locked (`+Z` up) box-seed generation (`aha_cands.py`) and differentiable silhouette/depth/Chamfer optimization (`depth_alignment.py`, `align_locked.py`).
   - **MARCO (`alignment/marco/`)**: DINOv2 correspondence matching and gravity-locked refinement (`refine_pose_better_a.py`, `conghui/pipeline/`).
   - **GT-3D-Free Selection & Repair**: 8-signal CPU-only seed selector (`select_best_seed.py`), automated SAM3 multi-object cluster splitting & transparent container completion (`refine_flagged_objects.py`), and Stage-D three-step delighting color projection & OCIO AgX surface calibration (`project_colors.py`, `project_colors_blender.py`).
4. **ReconViaGen-Agent Skill with Metered Astra (`skills/reconviagen-scene/`, `.agents/skills/reconviagen-scene`)**
   - Combines verified in-house 3D foregrounds with budget-scaled metered Astra / Blender 5.2 editable room architecture, procedural/programmatic PBR shaders, adaptive NBV view selection (`adaptive_views.py`), large-scene sub-zone partitioning (`>= 45 m²`), and automated geometry/PBR audits (`build_from_scratch.py`, `run_from_scratch.py`, and unified `profiles/hybrid-clean-universal/run_universal_hybrid.py`).

---

## Repository Structure

```text
ReconViaGen (branch: reconviagen-agent)
├── README.md
├── INPUT_SPEC.md                         # Calibrated RGB-D & 2D mask input contract
├── LICENSE
├── env.example                           # Environment variable configuration template
├── pyproject.toml & requirements*.txt    # Python dependencies
├── configs/
│   └── pipeline.yaml                     # Base SAM-3D-Objects pipeline configuration
├── train_mv_sam3d_ss_lora.py             # Main multi-view shape + soft-Dice pose trainer
├── train_scene.sh                        # Reproducible 6-source training launch script
├── dataset.py                            # Multi-source RGB-D + voxel dataset loader
├── native_multiview.py                   # Native multi-view SQLite catalog loader
├── pose_regression.py                    # Single-step pose regression head & readout
├── pose_task_loss.py                     # Pose geometry / symmetry / soft-Dice task loss
├── pose_voxel_dice.py                    # Differentiable 64^3 3D soft-Dice voxel loss
├── pose_ema.py                           # Exponential moving average for pose weights
├── pose_target_decoding.py               # 6D rotation / scale / translation decoding
├── pointmap_normalization.py             # Shared SSI multi-view pointmap normalization
├── view_pair_sampling.py                 # Wide-baseline view-pair sampler
├── mask_generator.py / mesh_io.py / training_rng.py
├── sam3d_objects/                        # Modified SAM-3D-Objects backbone & training pipeline
├── notebook/                             # Pipeline loading & mesh alignment utilities
├── scripts/
│   ├── hyperscene/                       # Stage-1 cache runtime & acceleration helpers
│   ├── hypersim_so/                      # Evaluation, alignment & depth helpers
│   └── scannetpp/                        # Large-object review prompts & mesh integrity checks
├── inference/
│   ├── cache.py                          # Stage-1 frozen shape & conditioning cache worker
│   ├── decode.py                         # Stage-2 two-view multidiffusion SLAT mesh decoder
│   ├── run_foreground_3seed.py           # Distributed 3-seed Stage-1 + pose + Stage-2 runner
│   ├── cb3_io.py / legacy_crop.py        # Multi-view case I/O & cropping
│   ├── config_compat.py / check_delta.py # Checkpoint compatibility & delta verification
│   ├── geometry_diagnostics.py           # World-space vertex & geometry transforms
│   └── phases.py / worker.py / queue_support.py
├── third_party/
│   └── mv_sam3d/                         # Multi-view SLAT multidiffusion Stage-2 decoder
├── alignment/
│   ├── aha3d_lite/                       # AHA3D Lite (DA.joint, box_seeds, align_locked, surfaces)
│   └── marco/                            # MARCO DINOv2 matching & pose refinement runtime
├── skills/
│   └── reconviagen-scene/                # Complete Agent Skill (SKILL.md, references, scripts, profiles)
│       ├── SKILL.md
│       ├── agents/openai.yaml
│       ├── references/                   # Workflow guides (hybrid-articulated-v2, hybrid-clean-universal, ...)
│       ├── scripts/                      # Registration, seed selection, Astra loop, Stage-D color proj
│       └── profiles/
│           ├── hybrid-articulated-v2/    # Flagship articulated router + 0.6mm QEM + v2.1 zero-API rescue
│           ├── hybrid-clean-universal/   # Unified 4-stage universal hybrid scaling ($0.50-$20+)
│           └── native-scaling/           # Legacy v8 prominent-object & contact grounding helpers
└── .agents/
    └── skills/reconviagen-scene          # Symlink -> ../../skills/reconviagen-scene
```

---

## Installation

### 1. Clone the `reconviagen-agent` branch

```bash
git clone -b reconviagen-agent https://github.com/GAP-LAB-CUHK-SZ/ReconViaGen.git
cd ReconViaGen
```

### 2. Python environments

We recommend two isolated conda environments:

- **Foreground model environment (`sam3d-objects`)** — PyTorch + CUDA + FlashAttention + SAM-3D-Objects dependencies:
  ```bash
  conda create -n sam3d-objects python=3.11 -y
  conda activate sam3d-objects
  pip install -r requirements.txt -r requirements.inference.txt -r requirements.p3d.txt
  pip install -e . --no-deps
  ```
- **Scene alignment & Blender/Agent environment (`reconscenenet`)** — Open3D, Trimesh, OpenCV, PyTorch (for MARCO/AHA3D Lite), `PyOpenColorIO`, and Blender 5.2+ (`BLENDER_BIN`).

### 3. Configure paths & verify setup

Copy `env.example` to `.env`, set your local checkpoint/dataset/API paths, and run the preflight doctor:

```bash
cp env.example .env
# Edit .env with your paths (SAM3D_CKPT_DIR, SCANNET_RAW_DIR, BLENDER_BIN, OPENAI_API_KEY, etc.)
source .env

python skills/reconviagen-scene/scripts/doctor.py
```

---

## Training

`train_mv_sam3d_ss_lora.py` trains the multi-view SAM-3D-Objects Sparse Structure LoRA model with single-step pose regression and 64³ differentiable **3D Soft-Dice voxel loss** (`pose_voxel_dice.py`).

Configure your dataset roots and base checkpoint via environment variables and launch:

```bash
bash train_scene.sh
```

Key flags used in our latest foreground checkpoint (`n032000_s020000`):
- `--load-views 2 --two-frame-pair --pair-min-deg 15 --mv-fuse avg --norm-recipe ssi_shared`
- `--lora-r 128 --lora-alpha 128 --translation-norm object --pose-convention official`
- `--pose-regression --pose-regression-freeze-shape --pose-regression-read final_pass`
- `--pose-task-loss --pose-geometry-objective soft_dice --pose-dice-resolution 64 --pose-dice-only`
- `--pose-ema-decay 0.999 --save-trainable-only`

---

## Foreground Inference & AHA3D Lite + MARCO Alignment

### 1. Prepare multi-view cases & run 3-seed foreground reconstruction

```bash
SK=skills/reconviagen-scene/scripts

# Prepare equal-footing GT-3D-free inputs (masks + metric depth + obs_anchors.json)
python "$SK/prepare_equal_inputs.py" --scene <SCENE_ID> --out <ROOM_DIR>

# Run 3-seed Stage-1 shape + Stage-2 MV-SAM3D SLAT decode + n032000_s020000 native pose
for SEED in 17 83 137; do
  python "$SK/candidates.py" \
    --audit <ROOM_DIR>/desk-audit.json \
    --repo "$(pwd)" \
    --out <ROOM_DIR>/native-${SEED} \
    --seed ${SEED} --gpu 0 --infer
done
```

For distributed multi-GPU batch inference across multiple rooms, use `inference/run_foreground_3seed.py`.

### 2. Register with AHA3D Lite + MARCO (gravity-locked `+Z` up) & select best seed

```bash
# AHA3D Lite (box_seeds + differentiable silhouette/depth/Chamfer DA.joint) + MARCO DINOv2 matching
python "$SK/register_aha3d_marco.py" \
  <SCENE_ID> <SRC_ROOM> <ROOM_DIR> \
  native-17:<AUDIT_JSON> native-83:<AUDIT_JSON> native-137:<AUDIT_JSON>

# GT-3D-free 8-signal CPU-only seed selection
python "$SK/select_best_seed.py" \
  --scene <SCENE_ID> --room <ROOM_DIR> --seeds 17 83 137

# Optional: automatic SAM3 sub-instance split & transparent-container rescue for flagged objects
python "$SK/refine_flagged_objects.py" --scene <SCENE_ID> --room <ROOM_DIR>
```

---

## Whole-Scene Reconstruction with the Agent Skill (`reconviagen-scene`)

This repository ships the skill directly at `skills/reconviagen-scene/` and symlinks it at `.agents/skills/reconviagen-scene` for automatic discovery by coding agents.

### Option A (Recommended): Unified Articulated Hybrid (`hybrid-articulated-v2`)

Routes genuinely articulated planar objects (cabinets, drawers, wardrobes, nightstands, doors, windows, microwaves, fridges, ovens, dishwashers — strictly excluding chairs/sofas/binders) to parametric GPT authoring with 40-frame Manhattan-snapped OBBs & floor/wall completion, runs parallel `0.6 mm` Open3D Quadric Decimation + semantic PBR (`26×–37×` smaller `.blend`, `~3.9×` faster Cycles), adds v2.1 `$0`-API missing small-object rescue + Neutral-0.35 delighting albedo baking, and verifies every declared joint with a real 65% open-door/open-drawer actuation render:

```bash
python skills/reconviagen-scene/profiles/hybrid-articulated-v2/run_unified_hybrid.py \
  --scene <SCENE_ID> \
  --budget 1.00 \
  --gpu 0 \
  --rescue-gpus 0,1,2 \
  --run-stage-d
```

### Option B: Static Universal Hybrid Clean Scaling (`$0.50` – `$20+` API budget)

Fuses Stage-0 `$0`-API Track A/B gating & physical contact grounding, Stage-1 native Blender 5.2 + Astra scene authoring, Stage-2 VLM → SAM3 → `n032000_s020000` missing small-object rescue, Stage-3 OCIO AgX exposure & scalar PBR calibration, and Stage-3b local ROI Cycles PSNR pruning:

```bash
python skills/reconviagen-scene/profiles/hybrid-clean-universal/run_universal_hybrid.py \
  --scene <SCENE_ID> \
  --budget 5.0 \
  --milestones 1,3,5 \
  --gpu 0 \
  --rescue-gpus 0 \
  --out-root outputs/hybrid_clean_universal
```

### Option C: Metered From-Scratch Pipeline + Stage-D Delighting Color Projection

```bash
SK=skills/reconviagen-scene/scripts

# Adaptive NBV view selection, Manhattan yaw canonicalization & metered Astra loop
python "$SK/run_from_scratch.py" \
  --scene <SCENE_ID> \
  --room <ROOM_DIR> \
  --limit-usd 1.00

# Stage D ($0 API): 3-step delighting foreground albedo baking + per-material surface calibration
python "$SK/project_colors.py" \
  --scene <SCENE_ID> \
  --room <ROOM_DIR> \
  --blend <ROOM_DIR>/scene_stage_c.blend
```

See [`skills/reconviagen-scene/SKILL.md`](skills/reconviagen-scene/SKILL.md) and [`skills/reconviagen-scene/references/`](skills/reconviagen-scene/references/) for full documentation of every stage, audit gate, and budget tier.

---

## Citation

If you find this repository helpful in your research, please consider citing:

```bibtex
@article{chang2025reconviagen,
  title={ReconViaGen: Towards Accurate Multi-view 3D Object Reconstruction via Generation},
  author={Chang, Jiahao and Ye, Chongjie and Wu, Yushuang and Chen, Yuantao and Zhang, Yidan and Luo, Zhongjin and Li, Chenghong and Zhi, Yihao and Han, Xiaoguang},
  journal={arXiv preprint arXiv:2510.23306},
  year={2025}
}
```
