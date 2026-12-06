from pathlib import Path
import os, sys, json

OUT = Path(os.environ["SNPP_BENCH_TOOLS"]).parent


def rd(path):
    return json.loads(path.read_text())


os.environ["ATTN_BACKEND"] = os.environ["SPARSE_ATTN_BACKEND"] = "flash_attn"
seed = int(sys.argv[-1])
job = Path(os.environ.get("SNPP_BENCH", OUT / "fill_ten" / str(seed)))
sys.path.insert(0, str(OUT.parent / "lasa1m_shape_followup_20261126/evaltools"))
import phases as ph
import torch, numpy as np

ph.cuda_init()
helper, _, _, loss = ph.runtime_setup()
from config_compat import inference_config

sys.path.insert(0, str(ph.SCALE / "tools"))
from check_delta import verify_raw_delta

plan_path = ph.SCALE / "evaluation" / "n032000_s020000" / "plan.json"
plan = ph.load(plan_path)
model = plan["checkpoint"]
assert model["name"] == "n032000_s020000"
pipe, core = helper.model_setup()
base = ph.torch_data(
    ph.verify(plan["base_reference"]["path"], plan["base_reference"]["sha256"])
)
pipe.load_state_dict(base["state_dict"], strict=True)
names = {n for n, p in pipe.named_parameters() if p.requires_grad}
assert len(names) == 444
ck = ph.torch_data(ph.verify(model["path"], model["sha256"]))
verify_raw_delta(model, ck, base["state_dict"], names, plan["base_reference"]["sha256"])
assert not pipe.load_state_dict(
    {n: ck["state_dict"][n] for n in names}, strict=False
).unexpected_keys
del ck, base
core.pose_task_config, _ = inference_config(
    loss.PoseTaskConfig, plan["current_pose_config"]
)
pipe.eval()


def infer(cache, seed):
    source = ph.torch_data(cache)
    data = helper.to_device(
        {k: source[k] for k in ("target", "context", "cond", "kw")}, "cuda"
    )
    helper.seed_all(seed)
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        pred = helper.predict(core, data)
    return {
        k: v[0].float().cpu().numpy().tolist()
        for k, v in zip(
            ("rotation", "scale", "translation"),
            loss.decode_pose(pred, core.pose_task_config, None)[:3],
        )
    }


canary = ph.load(ph.VAL / "manifest.json")[0]
proof = infer(canary["cache"], 42)
archive_path = ph.SCALE / "evaluation" / "n032000_s020000" / "poses" / "shard0.jsonl"
err = 0.0
if archive_path.is_file():
    for line in archive_path.read_text().splitlines():
        rec = json.loads(line)
        if rec.get("tag") == canary["tag"] and "n032000_s020000" in rec.get("poses", {}):
            archive = rec["poses"]["n032000_s020000"]
            err = max(np.max(np.abs(np.subtract(proof[k], archive[k]))) for k in proof)
            assert err < 2e-5, err
            break
(job / "model-check.json").write_text(
    json.dumps(
        dict(
            arm=model["name"],
            checkpoint=model["path"],
            sha256=model["sha256"],
            base_checkpoint=plan["base_reference"]["path"],
            shape=rd(OUT.parent / "lasa1m_shape_followup_20261126/winner.json"),
            validated_archive_tag=canary["tag"],
            max_abs_error=err,
            seed=seed,
        )
    )
)
for row in rd(job / "manifest.json"):
    import time

    while not Path(row["cache"]).is_file():
        if (job / "cache_failures" / (row["tag"] + ".json")).exists():
            raise ValueError(row["tag"])
        time.sleep(2)
    pose = infer(row["cache"], seed)
    (job / "poses" / (row["tag"] + ".json")).write_text(json.dumps(pose))
    print(seed, row["tag"], flush=True)
