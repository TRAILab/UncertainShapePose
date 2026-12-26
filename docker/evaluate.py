"""Compare the saved chairs with the Scan2CAD annotation, without utils/evo.py.

The limits were chosen before the first run. With 10 views the initial estimate already meets L2.
Exit code 1 if a limit is not met.

Usage: evaluate.py <run dir> <scannet_mini/data>
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch
import trimesh
from scipy.optimize import linprog
from scipy.spatial import ConvexHull, HalfspaceIntersection, cKDTree
from scipy.spatial.transform import Rotation

from reconstruct.optimizer import MeshExtractor
from reconstruct.utils import get_configs, get_decoder

SYMMETRY = {"__SYM_ROTATE_UP_2": 2, "__SYM_ROTATE_UP_4": 4, "__SYM_ROTATE_UP_INF": 36}


def rotation(matrix):
    return Rotation.from_matrix(matrix / np.linalg.norm(matrix, axis=0))


def compose(trs):
    w, x, y, z = trs["rotation"]
    out = np.eye(4)
    out[:3, :3] = Rotation.from_quat([x, y, z, w]).as_matrix() * np.array(trs["scale"])
    out[:3, 3] = trs["translation"]
    return out


def apply(pose, points):
    return points @ pose[:3, :3].T + pose[:3, 3]


def box(points, pose):
    """Corners in the world of the box that is axis-aligned in the object frame."""
    low, high = points.min(0), points.max(0)
    unit = np.array([[i, j, k] for i in (0, 1) for j in (0, 1) for k in (0, 1)])
    return apply(pose, low + unit * (high - low))


def box_iou(first, second):
    hulls = [ConvexHull(first), ConvexHull(second)]
    planes = np.vstack([h.equations for h in hulls])
    # Largest inscribed ball gives an interior point, if the boxes overlap.
    best = linprog([0, 0, 0, -1], A_ub=np.c_[planes[:, :3], np.ones(len(planes))],
                   b_ub=-planes[:, 3], bounds=[(None, None)] * 3 + [(0, None)])
    if not best.success or best.x[3] < 1e-6:
        return 0.0
    common = ConvexHull(HalfspaceIntersection(planes, best.x[:3]).intersections).volume
    return common / (hulls[0].volume + hulls[1].volume - common)


def compare(mesh, pose, truth, truth_pose, norm, symmetry):
    a = apply(pose, np.asarray(trimesh.sample.sample_surface(mesh, 10000)[0]))
    b = apply(truth_pose, np.asarray(trimesh.sample.sample_surface(truth, 10000)[0]))
    chamfer = cKDTree(a).query(b)[0].mean() + cKDTree(b).query(a)[0].mean()
    iou = box_iou(box(np.asarray(mesh.vertices), pose), box(np.asarray(truth.vertices), truth_pose))
    # DeepSDF frame = (CAD frame + offset) * scale
    to_norm = np.eye(4) * float(norm["scale"])
    to_norm[:3, 3] = float(norm["scale"]) * norm["offset"].reshape(3)
    to_norm[3, 3] = 1
    cad = pose @ to_norm
    shift = np.linalg.norm(cad[:3, 3] - truth_pose[:3, 3])
    turns = SYMMETRY.get(symmetry, 1)
    angle = min(np.degrees((rotation(cad[:3, :3]).inv() * rotation(truth_pose[:3, :3])
                            * Rotation.from_euler("y", 2 * np.pi * i / turns)).magnitude())
                for i in range(turns))
    ratio = np.linalg.norm(cad[:3, :3], axis=0) / np.linalg.norm(truth_pose[:3, :3], axis=0)
    return [iou, chamfer, shift, angle, 100 * abs(ratio.mean() - 1)]


def main():
    run, data = Path(sys.argv[1]), Path(sys.argv[2])
    np.random.seed(0)
    cube = np.array([[i, j, k] for i in (0, 1) for j in (0, 1) for k in (0, 1)], float)
    if abs(box_iou(cube, cube + [0.5, 0, 0]) - 1 / 3) > 1e-6:
        raise SystemExit("box_iou self-check failed")
    extractor = MeshExtractor(get_decoder(get_configs("configs/config_scannet.json")))
    scans = json.loads((data / "Scan2CAD/full_annotations.json").read_text())
    models = next(s for s in scans if s["id_scan"] == "scene0568_00")["aligned_models"]
    saved = torch.load(next(run.rglob("result_dataset_save.pth")), map_location="cpu")
    scene = saved["results"][0]
    rows = {"initial": [], "final": []}
    print("chair stage     IoU   CD[m]  trans[m]  rot[deg]  scale[%]")
    for item in scene["results"]:
        index = item["obj_id"]
        obj = item["results"][0]["results"][0]
        model = models[index]
        name = Path(model["catid_cad"]) / model["id_cad"]
        truth = trimesh.load(data / "ShapeNetCore.v2" / name / "models/model_normalized.obj", force="mesh")
        norm = np.load(data / "shapenet_preprocessed/NormalizationParameters" / f"{name}.npz")
        steps = obj["intermediate"]
        # T_oc is relative to the first camera; the last step links it to the world.
        camera = obj["t_world_obj"] @ steps["T_oc"][-1].detach().cpu().numpy()
        start = camera @ np.linalg.inv(steps["T_oc"][0].detach().cpu().numpy())
        for stage, code, pose in (("initial", steps["code"][0][:, 0].numpy(), start),
                                  ("final", obj["code"][:, 0], obj["t_world_obj"])):
            shape = extractor.extract_mesh_from_code(code)
            mesh = trimesh.Trimesh(shape["vertices"], shape["faces"], process=False)
            row = compare(mesh, pose, truth, compose(model["trs"]), norm, model["sym"])
            rows[stage].append(row)
            print(f"{index:5d} {stage:8s}" + "{:6.3f} {:7.3f} {:9.3f} {:9.1f} {:9.1f}".format(*row))
    first, last = (np.array(rows[k]) for k in ("initial", "final"))
    for stage, table in (("initial", first), ("final", last)):
        pose_ok = (table[:, 2] <= 0.2) & (table[:, 3] <= 20) & (table[:, 4] <= 20)
        print(f"{stage}: mean IoU {table[:, 0].mean():.3f}, mean CD {table[:, 1].mean():.3f} m, "
              f"IoU>0.25: {(table[:, 0] > 0.25).sum()}/{len(table)}, "
              f"CD<0.2: {(table[:, 1] < 0.2).sum()}/{len(table)}, pose: {pose_ok.sum()}/{len(table)}")
    total = scene["num_total_instances"]
    better = (last[:, 1] < first[:, 1]).sum()
    checks = [
        ("L1", len(last) == total == 4, f"all 4 chairs reconstructed: {len(last)}/{total}"),
        ("L2", (last[:, 0] > 0.25).sum() >= 2 and (last[:, 1] < 0.2).sum() >= 2,
         "final IoU > 0.25 for at least 2 chairs, and final CD < 0.2 m for at least 2 chairs"),
        ("L3", last[:, 1].mean() < first[:, 1].mean() and last[:, 0].mean() > first[:, 0].mean() and better >= 3,
         f"mean CD and mean IoU better than the initial estimate, CD better for at least 3 chairs: {better}"),
    ]
    for name, passed, text in checks:
        print(f"[demo] {name} {'PASS' if passed else 'FAIL'}: {text}")
    passed = all(item[1] for item in checks)
    print("[demo] RESULT:", "PASS" if passed else "FAIL")
    sys.exit(0 if passed else 1)


if __name__ == "__main__":
    main()
