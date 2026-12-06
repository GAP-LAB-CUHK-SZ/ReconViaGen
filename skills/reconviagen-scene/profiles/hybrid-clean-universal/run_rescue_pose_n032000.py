#!/usr/bin/env python3
"""Run native pose regression using our LATEST & STRONGEST `n032000_s020000` checkpoint."""
import json
import os
import sys
from pathlib import Path

import torch

os.environ["ATTN_BACKEND"] = os.environ["SPARSE_ATTN_BACKEND"] = "flash_attn"

REPO = Path("/root/csz/yingbo/reconviagen-scene")
sys.path.insert(0, str(REPO / "outputs/scannetpp_office_seed_retry/tools"))
sys.path.insert(0, str(REPO / "outputs/lasa1m_shape_followup_20261126/evaltools"))
import phases as ph

sys.path.insert(0, str(ph.SCALE / "tools"))
from check_delta import verify_raw_delta

N32K_CKPT = str(REPO / "outputs/lasa1m_scaling_h232882_40k_20261124/arms/n032000/runs/train/checkpoints/epoch=14-step=20000.ckpt")
N32K_SHA = "287332b29fcfafd113bc54696ecdaacde135e542c069322654ac3f583c0d2f2b"


def main():
    job = Path(sys.argv[1]).resolve()
    seed = int(sys.argv[2])
    ph.cuda_init()
    helper, _, _, loss = ph.runtime_setup()
    from config_compat import inference_config

    plan = ph.load(ph.POSE / "plan.json")
    pipe, core = helper.model_setup()
    base = ph.torch_data(ph.verify(plan["base_reference"]["path"], plan["base_reference"]["sha256"]))
    pipe.load_state_dict(base["state_dict"], strict=True)
    names = {n for n, p in pipe.named_parameters() if p.requires_grad}
    assert len(names) == 444

    model_info = {
        "name": "n032000_s020000",
        "path": N32K_CKPT,
        "sha256": N32K_SHA,
        "step": 20000,
        "training_plan": str(REPO / "outputs/lasa1m_scaling_h232882_40k_20261124/arms/n032000/launch_plan.json"),
    }
    ck = ph.torch_data(ph.verify(N32K_CKPT, N32K_SHA))
    verify_raw_delta(model_info, ck, base["state_dict"], names, plan["base_reference"]["sha256"])
    assert not pipe.load_state_dict({n: ck["state_dict"][n] for n in names}, strict=False).unexpected_keys
    del ck, base

    core.pose_task_config, _ = inference_config(loss.PoseTaskConfig, plan["current_pose_config"])
    pipe.eval()
    (job / "model-check.json").write_text(json.dumps({
        "arm": "n032000_s020000", "checkpoint": N32K_CKPT, "sha256": N32K_SHA,
        "base_checkpoint": plan["base_reference"]["path"], "seed": seed,
    }, indent=2) + "\n")

    def infer(cache_p, sd):
        source = ph.torch_data(cache_p)
        data = helper.to_device({k: source[k] for k in ("target", "context", "cond", "kw")}, "cuda")
        helper.seed_all(sd)
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            pred = helper.predict(core, data)
        return {
            k: v[0].float().cpu().numpy().tolist()
            for k, v in zip(("rotation", "scale", "translation"), loss.decode_pose(pred, core.pose_task_config, None)[:3])
        }

    (job / "poses").mkdir(exist_ok=True)
    rows = json.loads((job / "manifest.json").read_text())
    for row in rows:
        cache_p = Path(row["cache"])
        if not cache_p.is_file():
            print(f"  [WARN] missing cache {cache_p}", flush=True)
            continue
        pose = infer(cache_p, seed)
        (job / "poses" / f"{row['tag']}.json").write_text(json.dumps(pose, indent=2))
        print(f"  [n032000_s020000 pose seed={seed}] {row['tag']} ok", flush=True)


if __name__ == "__main__":
    main()
