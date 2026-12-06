#!/usr/bin/env bash
# ==============================================================================
# ReconViaGen-Agent: Multi-View Foreground Shape + Soft-Dice 3D Pose Training
# Reproduces the `n032000_s020000` 6-source mixed training recipe:
#   - 2-view wide-baseline (>= 15 deg) SAM3D Sparse Structure LoRA (r=128)
#   - Single-step pose regression with 64^3 differentiable 3D soft-Dice voxel loss
#   - Shared scale-shift-invariant pointmap normalization (`ssi_shared`)
#   - Pose EMA (decay=0.999) + trainable-only delta checkpoints
#
# Configure dataset roots and resume checkpoint via environment variables below.
# ==============================================================================
set -euo pipefail

PYTHON="${PYTHON:-python}"
DEVICES="${DEVICES:-2}"
BATCH_SIZE="${BATCH_SIZE:-4}"
ACCUM_STEPS="${ACCUM_STEPS:-12}"
NUM_WORKERS="${NUM_WORKERS:-6}"
MAX_STEPS="${MAX_STEPS:-20000}"
LR="${LR:-3e-6}"
SAVE_DIR="${SAVE_DIR:-outputs/train_reconviagen_agent/checkpoints}"

# Dataset roots & lists (override for your local data paths)
HYPERSIM_ROOT="${HYPERSIM_ROOT:?Set HYPERSIM_ROOT}"
HYPERSIM_TRAIN="${HYPERSIM_TRAIN:?Set HYPERSIM_TRAIN}"
HYPERSIM_VAL="${HYPERSIM_VAL:?Set HYPERSIM_VAL}"

LASA_ROOT="${LASA_ROOT:?Set LASA_ROOT}"
LASA_TRAIN="${LASA_TRAIN:?Set LASA_TRAIN}"
LASA_VAL="${LASA_VAL:?Set LASA_VAL}"
LASA_ALLOWLIST="${LASA_ALLOWLIST:?Set LASA_ALLOWLIST}"

REALSEE_ROOT="${REALSEE_ROOT:?Set REALSEE_ROOT}"
REALSEE_TRAIN="${REALSEE_TRAIN:?Set REALSEE_TRAIN}"
REALSEE_VAL="${REALSEE_VAL:?Set REALSEE_VAL}"
REALSEE_ALLOWLIST="${REALSEE_ALLOWLIST:?Set REALSEE_ALLOWLIST}"

MARCO_ROOT_DATA="${MARCO_ROOT_DATA:?Set MARCO_ROOT_DATA}"
MARCO_TRAIN="${MARCO_TRAIN:?Set MARCO_TRAIN}"
MARCO_VAL="${MARCO_VAL:?Set MARCO_VAL}"
MARCO_ALLOWLIST="${MARCO_ALLOWLIST:?Set MARCO_ALLOWLIST}"

HYPERSCENE_ROOT="${HYPERSCENE_ROOT:?Set HYPERSCENE_ROOT}"
HYPERSCENE_TRAIN="${HYPERSCENE_TRAIN:?Set HYPERSCENE_TRAIN}"
HYPERSCENE_VAL="${HYPERSCENE_VAL:?Set HYPERSCENE_VAL}"

LASA1M_EXTRA_ROOT="${LASA1M_EXTRA_ROOT:?Set LASA1M_EXTRA_ROOT}"
LASA1M_EXTRA_TRAIN="${LASA1M_EXTRA_TRAIN:?Set LASA1M_EXTRA_TRAIN}"
LASA1M_EXTRA_ALLOWLIST="${LASA1M_EXTRA_ALLOWLIST:?Set LASA1M_EXTRA_ALLOWLIST}"

POSE_GEN_POINTS="${POSE_GEN_POINTS:?Set POSE_GEN_POINTS (cached generated points JSON)}"
POSE_GEN_LATENT="${POSE_GEN_LATENT:?Set POSE_GEN_LATENT (cached generated latents JSON)}"
RESUME_CKPT="${RESUME_CKPT:?Set RESUME_CKPT (base 40k checkpoint path)}"

export ATTN_BACKEND="${ATTN_BACKEND:-flash_attn}"
export SPARSE_ATTN_BACKEND="${SPARSE_ATTN_BACKEND:-flash_attn}"
export LIDRA_SKIP_INIT=1

"${PYTHON}" -u train_mv_sam3d_ss_lora.py \
  --mix-train \
  --mix-ratio "1:1:5:1:1:1" \
  --hypersim-data-root "${HYPERSIM_ROOT}" \
  --hypersim-include-list "${HYPERSIM_TRAIN}" \
  --hypersim-val-list "${HYPERSIM_VAL}" \
  --hypersim-voxel-source sam3d_oa_frontfix_o3d \
  --lasa-data-root "${LASA_ROOT}" \
  --lasa-include-list "${LASA_TRAIN}" \
  --lasa-val-list "${LASA_VAL}" \
  --lasa-voxel-source sam3d_oa_frontfix_o3d \
  --lasa-frame-allowlist "${LASA_ALLOWLIST}" \
  --realsee3d-data-root "${REALSEE_ROOT}" \
  --realsee3d-include-list "${REALSEE_TRAIN}" \
  --realsee3d-val-list "${REALSEE_VAL}" \
  --realsee3d-voxel-source sam3d_oa_frontfix_o3d \
  --realsee3d-frame-allowlist "${REALSEE_ALLOWLIST}" \
  --marco-data-root "${MARCO_ROOT_DATA}" \
  --marco-include-list "${MARCO_TRAIN}" \
  --marco-val-list "${MARCO_VAL}" \
  --marco-voxel-source sam3d_oa_frontfix_o3d \
  --marco-frame-allowlist "${MARCO_ALLOWLIST}" \
  --hyperscene-data-root "${HYPERSCENE_ROOT}" \
  --hyperscene-include-list "${HYPERSCENE_TRAIN}" \
  --hyperscene-val-list "${HYPERSCENE_VAL}" \
  --hyperscene-voxel-source legacy \
  --nymeriaplus-data-root "${LASA1M_EXTRA_ROOT}" \
  --nymeriaplus-include-list "${LASA1M_EXTRA_TRAIN}" \
  --nymeriaplus-frame-allowlist "${LASA1M_EXTRA_ALLOWLIST}" \
  --nymeriaplus-voxel-source sam3d_oa_frontfix_o3d \
  --frame-allowlist-missing error \
  --strict-data-errors \
  --devices "${DEVICES}" \
  --ddp-backend nccl \
  --batch-size "${BATCH_SIZE}" \
  --accumulate-grad-batches "${ACCUM_STEPS}" \
  --num-workers "${NUM_WORKERS}" \
  --load-views 2 \
  --two-frame-pair \
  --pair-min-deg 15 \
  --lora-r 128 \
  --lora-alpha 128 \
  --translation-norm object \
  --uniform-t \
  --mv-fuse avg \
  --norm-recipe ssi_shared \
  --view-weight-0 0.0 \
  --rand-crop \
  --rand-crop-box-factor 1.0 \
  --pose-convention official \
  --pose-regression \
  --pose-regression-objective mean_noise \
  --pose-regression-min-t 0.3 \
  --pose-regression-freeze-shape \
  --pose-regression-read final_pass \
  --pose-regression-loss-mult 1.0 \
  --pose-regression-terminal-prob 1.0 \
  --pose-regression-conditional-only \
  --pose-regression-include-pose-d \
  --pose-task-loss \
  --pose-geometry-objective soft_dice \
  --pose-dice-resolution 64 \
  --pose-geometry-weight 1.0 \
  --pose-rotation-weight 0.0 \
  --pose-latent-weight 0.0 \
  --pose-regularity-weight 0.0 \
  --pose-dice-only \
  --pose-geometry-source generated \
  --pose-geometry-points 512 \
  --pose-shape-condition generated \
  --pose-generated-points "${POSE_GEN_POINTS}" \
  --pose-generated-latent "${POSE_GEN_LATENT}" \
  --lr "${LR}" \
  --pose-lr-mult 1.0 \
  --schedule-total-steps "${MAX_STEPS}" \
  --warmup-steps 200 \
  --max-steps "${MAX_STEPS}" \
  --save-every 1000 \
  --full-state-every 1000 \
  --pose-ema-decay 0.999 \
  --save-trainable-only \
  --no-val \
  --resume "${RESUME_CKPT}" \
  --save-dir "${SAVE_DIR}" \
  "$@"
