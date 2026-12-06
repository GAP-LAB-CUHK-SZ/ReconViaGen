"""Run a measured room from inventory to a review queue. Keep all proposals in a separate revision."""

import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

from audit_desks import read


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profile", type=Path)
    parser.add_argument(
        "--prepare-only",
        action="store_true",
        help="Prepare the candidate inputs without GPU inference or new SAM masks",
    )
    args = parser.parse_args()
    cfg = read(args.profile)
    repo = Path(cfg["repo"]).resolve()
    run = Path(cfg["run"]).resolve()
    run.mkdir(exist_ok=True, parents=True)
    digest = hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest()
    receipt = run / "profile.sha256"
    if receipt.exists() and receipt.read_text() != digest:
        raise ValueError("Use a separate revision for a changed profile")
    receipt.write_text(digest)
    folder = Path(__file__).resolve().parent

    def path(key):
        return (repo / cfg[key]).resolve()

    def execute(name, argv):
        subprocess.run(
            [sys.executable, folder / name, *map(str, argv)], cwd=repo, check=True
        )

    observations = [repo / p for p in cfg.get("observations", [])]

    def audit(dest):
        opts = []
        if "foreground_audit" in cfg:
            source = path("foreground_audit")
            if "mask_owners" in cfg:
                opts += [
                    "--owners",
                    path("mask_owners"),
                    "--id-map",
                    path("mask_id_map"),
                ]
            if "mask_reference_scene" in cfg:
                opts += ["--reference-scene", path("mask_reference_scene")]
        else:
            source = dest / "desk-audit.json"
            obs_anchors = path("obs_anchors") if "obs_anchors" in cfg else (path("projection").parent / "obs_anchors.json" if "projection" in cfg else None)
            if obs_anchors is None:
                raise ValueError("Supply obs_anchors (from prepare_equal_inputs.py) in room profile; GT 3D .ply is disabled")
            args = [
                "--scene",
                path("scene"),
                "--reference",
                path("reference"),
                "--tables",
                path("tables"),
                "--inventory",
                path("inventory"),
                "--obs-anchors",
                obs_anchors,
                "--out",
                dest,
                "--include-unreviewed",
            ]
            if "removed" in cfg:
                args += ["--removed", path("removed")]
            if observations:
                args += ["--observations", *observations]
            execute("audit_desks.py", args)
            if "projection" in cfg:
                opts += ["--owners", path("projection"), "--scan-ids"]
        review = dest / "whole-mask-review"
        if "ids" in cfg:
            opts += ["--ids", *cfg["ids"]]
        if "mask_decisions" in cfg:
            opts += ["--decisions", path("mask_decisions")]
        execute(
            "review_masks.py",
            ["--audit", source, "--out", review, *opts],
        )
        return review / "reviewed-audit.json"

    auditfile = audit(run / "inventory")
    if (
        "foreground_audit" not in cfg
        and "projection" in cfg
        and not args.prepare_only
        and any(
            r["next_step"] == "discover_or_repair_masks"
            for r in read(auditfile)["instances"]
            if "ids" not in cfg or r["id"] in cfg["ids"]
        )
    ):
        work = run / "mask-work"
        evidence = run / "new-observations"
        if not (work / "predict_sam.py").exists():
            opts = ["--views", cfg["mask_views"]] if "mask_views" in cfg else []
            if "ids" in cfg:
                opts += ["--ids", *cfg["ids"]]
            execute(
                "mask_worklist.py",
                [
                    "--audit",
                    auditfile,
                    "--repo",
                    repo,
                    "--out",
                    work,
                    "--projection",
                    path("projection"),
                    *opts,
                ],
            )
        if not (evidence / "admissions.json").exists():
            prefix = Path(cfg.get("sam_env", "/root/miniconda3/envs/sam3"))
            libs = [
                *prefix.glob("lib/python*/site-packages/nvidia/*/lib"),
                prefix / "lib",
            ]
            env = dict(
                os.environ,
                PYTHONPATH=cfg.get("sam_source", "/root/csz/yingbo/sam3"),
                CUDA_VISIBLE_DEVICES=str(cfg.get("gpu", 0)),
                LD_LIBRARY_PATH=os.pathsep.join(map(str, libs)),
            )
            subprocess.run(
                [prefix / "bin/python", work / "predict_sam.py", "--once"],
                env=env,
                check=True,
            )
            execute(
                "admit_masks.py",
                [
                    "--audit",
                    auditfile,
                    "--work",
                    work,
                    "--projection",
                    path("projection"),
                    "--out",
                    evidence,
                ],
            )
        observations.append(evidence)
        auditfile = audit(run / "updated-inventory")
    inventory = read(auditfile)
    queue = []
    allowed = set(cfg.get("ids", [r["id"] for r in inventory["instances"]]))
    ready = [
        r["id"]
        for r in inventory["instances"]
        if r["id"] in allowed and r["next_step"] == "prepare_model_inputs"
    ]
    seed = cfg.get("seed", 17)
    job = run / (
        f"prepared-seed-{seed}"
        if args.prepare_only and "projection" in cfg
        else f"seed-{seed}"
    )
    if ready:
        execute(
            "candidates.py",
            [
                "--repo",
                repo,
                "--audit",
                auditfile,
                "--out",
                job,
                "--seed",
                seed,
                "--ids",
                *ready,
                "--gpu",
                cfg.get("gpu", 0),
                *([] if args.prepare_only else ["--infer"]),
            ],
        )
    for row in inventory["instances"]:
        i = row["id"]
        if i not in allowed or row["state"] == "installed":
            continue
        decision = "more_mask_evidence" if i not in ready else "inputs_prepared"
        entry = dict(id=i, label=row["label"])
        if "desk" in row:
            entry["desk"] = row["desk"]
        if i in ready and not args.prepare_only:
            tag = f"{row['scene']}_{i:04}"
            case = job / "cases" / tag
            entry["native_mesh"] = str(
                job / "stage2_ours" / tag / "canonical_stage2.glb"
            )
            entry["native_pose"] = str(job / "poses" / (tag + ".json"))
            entry["views"] = str(case / "views.json")
            views = read(case / "views.json")
            truth = next(
                (
                    repo / t.format(scene=row["scene"], id=i)
                    for t in cfg.get("truth_templates", [])
                    if (repo / t.format(scene=row["scene"], id=i)).is_file()
                ),
                None,
            )
            decision = "needs_3d_reference" if not truth else "inspect_structure"
            if truth:
                execute(
                    "inspect_candidate.py",
                    [
                        "--repo",
                        repo,
                        "--audit",
                        auditfile,
                        "--job",
                        job,
                        "--id",
                        i,
                        "--truth",
                        truth,
                    ],
                )
                entry["inspection"] = str(job / "inspection" / tag / "metrics.json")
            if not (views["witness"] or views["official"]):
                decision = "more_independent_views"
        queue.append(dict(**entry, decision=decision))
    result = run / ("prepared.json" if args.prepare_only else "review-queue.json")
    result.write_text(json.dumps(queue, ensure_ascii=False, indent=1))
    print(result)


if __name__ == "__main__":
    main()
