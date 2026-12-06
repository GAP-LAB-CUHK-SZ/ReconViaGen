#!/usr/bin/env python3
"""Stage 0 $0-API Training-Only Physical Contact Grounding for Hybrid v8.

Computes observed horizontal support surfaces strictly from training `obs_anchors.json` +
`obs_clouds/<ID>.npy` + `zones/survey_summary.json` (zero GT-3D, zero holdout access), and
gently settles floating or slightly sunk visible `inhouse/` foreground meshes onto the
nearest overlapping floor or furniture top plane (`|dz| <= 0.12m`).

Wall-mounted, ceiling-mounted, and suspended objects (no overlapping support plane within
[-0.12m, +0.14m] of their 2nd-percentile bottom Z) are left untouched.
"""
import argparse
import json
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np

REPO = Path("/root/csz/yingbo/reconviagen-scene")
BLENDER = str(REPO / "outputs/scannetpp_demo_supervision_20261125/blender.sh")

NO_GROUND_KEYWORDS = (
    "wall", "ceiling", "lamp", "light", "clock", "poster", "board", "panel",
    "curtain", "blinds", "window", "hook", "hanger", "duct", "pipe", "cable",
    "switch", "socket", "sign", "picture", "frame", "mirror", "ventil",
    "projector", "camera", "extinguisher", "thermostat", "screen", "banner",
)

SUPPORT_SURFACE_KEYWORDS = (
    "desk", "table", "counter", "cabinet", "shelf", "bench", "stand",
    "cart", "rack", "bed", "sofa", "stool", "chair", "windowsill", "box",
    "workbench", "drawer", "chest", "nightstand", "dresser", "pedestal",
)

BLENDER_INSPECT_AND_GROUND = r"""
import bpy, json, re, sys
import numpy as np
from pathlib import Path

args = sys.argv[sys.argv.index('--') + 1:]
mode = args[0]

if mode == 'inspect':
    out_p = Path(args[1])
    rows = []
    for ob in bpy.context.scene.objects:
        if ob.type != 'MESH' or ob.hide_render or not ob.name.startswith('inhouse/'):
            continue
        m = re.search(r'_(\d+) ', ob.name)
        iid = int(ob.get('instance_id', m[1] if m else -1))
        if iid < 0 or len(ob.data.vertices) < 12:
            continue
        co = np.empty(len(ob.data.vertices) * 3, dtype='f4')
        ob.data.vertices.foreach_get('co', co)
        M = np.asarray(ob.matrix_world, dtype='f4')
        w = co.reshape(-1, 3) @ M[:3, :3].T + M[:3, 3]
        rows.append({
            'id': iid,
            'name': ob.name,
            'x_lo': float(np.percentile(w[:, 0], 5)),
            'x_hi': float(np.percentile(w[:, 0], 95)),
            'y_lo': float(np.percentile(w[:, 1], 5)),
            'y_hi': float(np.percentile(w[:, 1], 95)),
            'z_p2': float(np.percentile(w[:, 2], 2)),
            'z_p98': float(np.percentile(w[:, 2], 98)),
        })
    out_p.write_text(json.dumps(rows))

elif mode == 'apply':
    shifts = {int(k): float(v) for k, v in json.loads(Path(args[1]).read_text()).items()}
    out_blend = Path(args[2])
    moved = 0
    for ob in bpy.context.scene.objects:
        if ob.type != 'MESH' or ob.hide_render or not ob.name.startswith('inhouse/'):
            continue
        m = re.search(r'_(\d+) ', ob.name)
        iid = int(ob.get('instance_id', m[1] if m else -1))
        if iid in shifts:
            ob.location.z += shifts[iid]
            moved += 1
    bpy.context.preferences.filepaths.save_version = 0
    bpy.ops.wm.save_as_mainfile(filepath=str(out_blend), compress=True)
    print(f'[ground_contacts] Applied Z grounding shifts to {moved} foreground meshes -> {out_blend}')
"""


def rd(p: Path):
    return json.loads(p.read_text())


def wr(p: Path, obj):
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2) + "\n")
    tmp.replace(p)


def xy_overlap_ratio(ax0, ax1, ay0, ay1, bx0, bx1, by0, by1) -> float:
    iw = max(0.0, min(ax1, bx1) - max(ax0, bx0))
    ih = max(0.0, min(ay1, by1) - max(ay0, by0))
    area_a = max(1e-6, (ax1 - ax0) * (ay1 - ay0))
    return (iw * ih) / area_a


def build_support_planes(inputs: Path, obs: dict, z_floor: float) -> list[dict]:
    planes = []
    for anc in obs.get("anchors", []):
        aid = int(anc["id"])
        lbl = str(anc.get("label", "")).lower()
        if not any(k in lbl for k in SUPPORT_SURFACE_KEYWORDS):
            continue
        sz = anc.get("size") or [0.0, 0.0, 0.0]
        if float(sz[0]) * float(sz[1]) < 0.08:
            continue
        cp = inputs / anc.get("cloud_path", f"obs_clouds/{aid}.npy")
        top_z = float(anc["hi"][2])
        if cp.is_file():
            pts = np.load(cp)
            if len(pts) >= 25:
                top_z = float(np.percentile(pts[:, 2], 93))
        if top_z <= z_floor + 0.10:
            continue
        planes.append({
            "id": aid,
            "label": anc["label"],
            "x_lo": float(anc["lo"][0]) - 0.04,
            "x_hi": float(anc["hi"][0]) + 0.04,
            "y_lo": float(anc["lo"][1]) - 0.04,
            "y_hi": float(anc["hi"][1]) + 0.04,
            "top_z": top_z,
        })
    return planes


def ground_contacts(inputs: Path, work_dir: Path, blend_path: Path) -> dict:
    obs = rd(inputs / "obs_anchors.json")
    anc_by_id = {int(a["id"]): a for a in obs.get("anchors", [])}
    surv_p = work_dir / "zones/survey_summary.json"
    surv = rd(surv_p) if surv_p.is_file() else {}
    man = rd(inputs / "hybrid_manifest.json")
    z_floor = float(surv.get("z_floor_m") if surv.get("z_floor_m") is not None else man["room_bounds"][0][2])
    z_ceil = float(surv.get("z_ceiling_m") if surv.get("z_ceiling_m") is not None else man["room_bounds"][1][2])

    support_planes = build_support_planes(inputs, obs, z_floor)
    env = dict(os.environ)

    with tempfile.TemporaryDirectory(prefix="hyb_gnd_") as td:
        tmp = Path(td)
        py_p = tmp / "gnd.py"
        py_p.write_text(BLENDER_INSPECT_AND_GROUND)
        insp_p = tmp / "fg_boxes.json"
        subprocess.run(
            ["bash", BLENDER, "-b", "--disable-autoexec", str(blend_path), "--python-exit-code", "1",
             "-P", str(py_p), "--", "inspect", str(insp_p)],
            env=env, check=True, capture_output=True, text=True, timeout=120,
        )
        fg_rows = rd(insp_p)

        shifts = {}
        details = []
        for row in fg_rows:
            iid = int(row["id"])
            anc = anc_by_id.get(iid) or {}
            lbl = str(anc.get("label") or row["name"]).lower()
            if any(k in lbl for k in NO_GROUND_KEYWORDS):
                continue
            z_p2 = float(row["z_p2"])
            z_p98 = float(row["z_p98"])
            # Skip ceiling-hung objects
            if z_p98 >= z_ceil - 0.22 and z_p2 > z_floor + 0.90:
                continue

            best_target = None
            best_source = None
            best_abs_dz = 999.0

            # 1. Floor support check
            dz_floor = z_floor - z_p2
            if -0.10 <= dz_floor <= 0.14:
                best_target = z_floor
                best_source = "floor"
                best_abs_dz = abs(dz_floor)

            # 2. Overlapping furniture support surface check
            for sp in support_planes:
                if sp["id"] == iid:
                    continue
                ov = xy_overlap_ratio(row["x_lo"], row["x_hi"], row["y_lo"], row["y_hi"],
                                      sp["x_lo"], sp["x_hi"], sp["y_lo"], sp["y_hi"])
                if ov < 0.28:
                    continue
                dz = sp["top_z"] - z_p2
                if -0.10 <= dz <= 0.14 and abs(dz) < best_abs_dz:
                    best_target = sp["top_z"]
                    best_source = f"anchor:{sp['id']}:{sp['label']}"
                    best_abs_dz = abs(dz)

            if best_target is None:
                continue
            dz = float(np.clip(best_target - z_p2, -0.11, 0.12))
            if abs(dz) < 0.004:
                continue
            shifts[str(iid)] = round(dz, 4)
            details.append({
                "id": iid,
                "label": anc.get("label", ""),
                "support": best_source,
                "z_p2_before": round(z_p2, 4),
                "target_z": round(best_target, 4),
                "dz_applied": round(dz, 4),
            })

        if shifts:
            sh_p = tmp / "shifts.json"
            wr(sh_p, shifts)
            out_tmp = tmp / "grounded.blend"
            subprocess.run(
                ["bash", BLENDER, "-b", "--disable-autoexec", str(blend_path), "--python-exit-code", "1",
                 "-P", str(py_p), "--", "apply", str(sh_p), str(out_tmp)],
                env=env, check=True, capture_output=True, text=True, timeout=120,
            )
            same_fs_tmp = blend_path.with_suffix(".grounded.tmp.blend")
            shutil.copy2(out_tmp, same_fs_tmp)
            os.replace(same_fs_tmp, blend_path)

    report = {
        "scene": man["scene"],
        "z_floor_m": round(z_floor, 4),
        "support_planes_count": len(support_planes),
        "visible_fg_checked": len(fg_rows),
        "grounded_count": len(details),
        "max_abs_dz_m": round(max((abs(d["dz_applied"]) for d in details), default=0.0), 4),
        "grounded_items": details,
    }
    wr(work_dir / "zones/contact_grounding_report.json", report)
    print(
        f"[STAGE-0 CONTACT GROUNDING] {man['scene']}: grounded {len(details)}/{len(fg_rows)} visible foregrounds "
        f"(floor_z={z_floor:.3f}m, planes={len(support_planes)}, max|dz|={report['max_abs_dz_m']:.3f}m)",
        flush=True,
    )
    return report


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--inputs", type=Path, required=True)
    ap.add_argument("--work", type=Path, required=True)
    ap.add_argument("--blend", type=Path, default=None)
    args = ap.parse_args()
    blend = (args.blend or (args.work / "material_inputs/base_foregrounds.blend")).resolve()
    ground_contacts(args.inputs.resolve(), args.work.resolve(), blend)


if __name__ == "__main__":
    main()
