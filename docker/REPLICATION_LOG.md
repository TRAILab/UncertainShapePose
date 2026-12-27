---
venue: ICRA
year: 2024
repo: TRAILab__UncertainShapePose
url: https://github.com/TRAILab/UncertainShapePose
commit: 70bc9be
paper: "Uncertainty-aware 3D Object-Level Mapping with Deep Shape Priors"
languages: Python
ros: none
upstream_docker: none
replication_files: Dockerfile, Dockerfile.dockerignore, docker/fetch_data.sh, docker/run_demo.sh, docker/evaluate.py, docker/suggested_fixes.patch
base_image: python:3.9-slim-bookworm
gpu_required: "yes"
data: "downloaded, authors' public Google Drive: ScanNet/Scan2CAD mini subset with one scene (147 MB, 4 GB unpacked) and chair DeepSDF weights (16 MB)"
demo: README demo, 4 chairs of ScanNet scene0568_00 from 10 views, then our own comparison with the Scan2CAD annotation
run_command: docker/fetch_data.sh <data> && docker build -t osrr/trailab__uncertainshapepose:demo . && docker run --rm --init --gpus all --user "$(id -u):$(id -g)" -v <data>:/opt/app/data:ro -v "$PWD/out":/output osrr/trailab__uncertainshapepose:demo
result: partial
result_detail: "demo scene only: 4/4 chairs reconstructed with seeds 1 and 2; mean Chamfer distance 0.081 m (initial) to 0.073 / 0.068 m, mean 3D IoU 0.484 to 0.533 / 0.502, 9-DoF pose correct 1/4 to 3/4 / 2/4; the paper's tables (954 chairs, 256 tables, KITTI) were not tested"
fixes: no Dockerfile upstream, added a CUDA 11.6 image; addict pinned to 2.3.0 because saved results cannot be reloaded with 2.4.0; Xvfb with the Mesa softpipe driver because Open3D pictures were black with the default driver; own evaluation because the IoU of utils/evo.py is always nan
image_size: 6.2 GB
build_minutes: 3
work_minutes: 170
date: "2026-12-26"
---

## Summary

The method estimates a 9-DoF pose and a DeepSDF shape, with uncertainty, for each object seen in RGB-D views. The
README demo runs unmodified and reconstructs all 4 chairs of the authors' sample scene. The optimization improves the
initial estimate on average, by a modest amount and not for every chair. One scene cannot confirm the paper's tables.

## Repository

`run_system.py` does everything: frame selection, initial pose, 200 iterations, pictures and evaluation. The sample
contains real ground truth: Scan2CAD poses and the ShapeNet models of the chairs. By default:

- the initial pose is not taken from the ground truth: it is an ICP fit of a mean chair to one frame;
- object masks and the association of frames to objects do come from the ScanNet/Scan2CAD annotation. The
  Mask2Former masks in the download are not used by this command.

## Steps

1. The Drive folder opens without login. Only the chair weights and the mini subset were downloaded.
2. Criterion written before the first run:
   - L1: all 4 chairs reconstructed, seeds 1 and 2.
   - L2: at least 2 of 4 chairs with IoU > 0.25 and 2 of 4 with Chamfer distance (CD) < 0.2 m. Table I gives rates of
     0.682 and 0.662 with 3 views; there is no 10-view row.
   - L3: mean CD and mean IoU better than the initial estimate, and CD better for at least 3 of 4 chairs.
3. The first build failed on our own pins (scikit-image 0.20 against scipy 1.10.1); changed to scikit-image 0.19.3.
4. The first run (1 view) finished, but its saved results could not be read back:
   `'ForceKeyErrorDict' object has no attribute '__frozen'`. addict 2.3.0 solves it.
5. After the 10-view runs, every 3D picture and GIF checked was completely black. Cause: Open3D's screen capture with
   Mesa's default software driver under Xvfb. `GALLIUM_DRIVER=softpipe` solves it. The full default run was repeated
   with the final image: same metrics (CD within 0.001 m), and the final 3D pictures are no longer black.

pytorch3d, which the README asks for, was not installed: no file of the repository imports it.

## Result

Our metrics, from the saved poses and shape codes (first computer, Quadro P3000):

| run | stage | mean IoU | mean CD | IoU > 0.25 | CD < 0.2 m | pose correct |
|---|---|---|---|---|---|---|
| 10 views, seeds 1, 2 | initial | 0.484 | 0.081 m | 4/4 | 4/4 | 1/4 |
| 10 views, seed 1 | final | 0.533 | 0.073 m | 4/4 | 4/4 | 3/4 |
| 10 views, seed 2 | final | 0.502 | 0.068 m | 4/4 | 4/4 | 2/4 |
| 1 view, seed 1 | initial | 0.365 | 0.151 m | 2/4 | 3/4 | 0/4 |
| 1 view, seed 1 | final | 0.375 | 0.132 m | 3/4 | 4/4 | 0/4 |

"Pose correct" is the paper's rule: 0.2 m, 20 degrees and 20 % scale. All three levels passed. How to read them:

- L2 says little here: with 10 views the initial estimate already passes it for all 4 chairs.
- L3 passed exactly at its limit: CD improved for 3 of 4 chairs in each run. Chair 9 got worse with seed 1, chair 7
  slightly with seed 2. Chair 9 keeps a scale error near 47 % and its rotation error grows from 11 to 27-29 degrees.
- With 1 view, 3 of 4 chairs start about 160-180 degrees wrong from the ICP, and the optimization does not turn them.
  The two cases also use a different frame for the initial pose, so the gain is not only due to the number of views.

Optimization took 127-146 s per chair (README: 40-60 s; the paper used a V100).

Two defects in the released `utils/evo.py`:

- `box3d_overlap` is called but never imported, and an `except` hides the error: the IoU is always nan.
- The DeepSDF offset is added without rotating and scaling it. This moved the evaluated meshes by 0.02 to 0.15 m. For
  chair 7 (seed 1) it reports a CD of 0.110 m; the saved mesh gives 0.055 m. Applying the same formula to the saved
  mesh gives 0.110 m again. Whether the paper's numbers were made with this version is not known.

## How to reproduce

```
git clone -b osrr-replication https://github.com/OpenSourceRoboticsRepos/TRAILab__UncertainShapePose.git
cd TRAILab__UncertainShapePose
pip install gdown
docker/fetch_data.sh <data>
docker build -t osrr/trailab__uncertainshapepose:demo .
mkdir -p out
docker run --rm --init --gpus all --user "$(id -u):$(id -g)" -v <data>:/opt/app/data:ro -v "$PWD/out":/output osrr/trailab__uncertainshapepose:demo
```

About 12 minutes on a 6 GB GPU. Add `-e SEED=2` or `-e VIEWS=1` for the other runs. `<data>` is an absolute path.

## Limitations / notes

- Not tested: Tables I and II (all ScanNet scenes, needs accepted terms), Table III (KITTI), the baselines, tables and
  cars, and the calibration of the uncertainty. The README says guidance for full ScanNet and KITTI is still to come.
- `work_minutes` is clock time; more than 80 of the 170 minutes were waiting for the shared GPU.
- On the first computer `docker/fetch_data.sh` was not run as a whole. This was done later, see "Test of this branch".

## Reviewer note (2026-12-26)

- Chamfer distances recomputed from the saved world meshes with separate code (20000 points): means 0.071 / 0.068 /
  0.131 m for 10 views seed 1, 10 views seed 2 and 1 view, within 0.003 m of the table for every chair. Both
  `utils/evo.py` defects confirmed in the source.
- Result changed from success to **partial**: the demo works, but the paper's tables were not compared, only one
  scene with four chairs was run, and one of the chairs got worse in its rotation.

## Test of this branch

Second computer (RTX 3090), new image, data from `docker/fetch_data.sh` run as a whole from an empty folder (3.7
minutes). gdown saved one file readable only by its owner, so a `chmod` was added to the script.

Demo with 10 views. All limits are the ones of the first computer.

| run | mean IoU | mean CD | CD better | pose correct | RESULT |
|---|---|---|---|---|---|
| initial estimate | 0.484 | 0.081 m | - | 1/4 | - |
| seed 1 (first computer) | 0.503 (0.533) | 0.071 m (0.073) | 4/4 (3/4) | 2/4 (3/4) | PASS |
| seed 2 (first computer) | 0.507 (0.502) | 0.074 m (0.068) | 3/4 (3/4) | 2/4 (2/4) | PASS |

| chair | stage | IoU | CD | translation | rotation | scale |
|---|---|---|---|---|---|---|
| 7 | initial | 0.462 | 0.060 m | 0.027 m | 12.6 deg | 9.3 % |
| 7 | seed 1 / 2 | 0.503 / 0.486 | 0.055 / 0.062 m | 0.056 / 0.074 m | 11.5 / 11.0 deg | 8.9 / 8.7 % |
| 8 | initial | 0.440 | 0.084 m | 0.073 m | 25.6 deg | 6.0 % |
| 8 | seed 1 / 2 | 0.549 / 0.539 | 0.063 / 0.065 m | 0.040 / 0.038 m | 8.2 / 7.7 deg | 2.8 / 3.1 % |
| 9 | initial | 0.389 | 0.110 m | 0.106 m | 11.2 deg | 51.0 % |
| 9 | seed 1 / 2 | 0.361 / 0.374 | 0.105 / 0.110 m | 0.133 / 0.132 m | 27.4 / 27.4 deg | 46.8 / 46.6 % |
| 10 | initial | 0.647 | 0.070 m | 0.055 m | 1.9 deg | 21.3 % |
| 10 | seed 1 / 2 | 0.597 / 0.629 | 0.061 / 0.057 m | 0.090 / 0.077 m | 6.0 / 5.5 deg | 20.9 / 20.4 % |

The gain in shape distance is small, and the translation error grows for three of the four chairs. Chair 8 improves
clearly. Chair 10 misses the 20 % scale limit by less than one point. Optimization took 49-183 s per chair, on a GPU shared with other programs,
so this says nothing about the speed in the paper.

### `utils/evo.py`, tested on the saved results

- **IoU**: with pytorch3d 0.7.2 installed the released file still gives nan, because the name is not imported. With
  `from pytorch3d.ops import box3d_overlap` it gives numbers.
- **Offset**: `utils/io.py` and `utils/shapenet_preprocessed.py` use x_norm = (x + offset) * scale. With the files of
  the sample this puts the box centre of each CAD model at 0 and its largest radius at 0.971 (= 1/1.03, as in
  DeepSDF). `utils/evo.py` uses x_norm = x * scale + offset, and in `estimation_to_world` it adds the offset in the
  world axes. The two functions do not cancel: the mesh is moved away from `t_world_obj`, the pose with which
  `run_system.py` saves the same mesh. No order of the transform was found for which the file is right.
- `transform_obj_to_deepsdf_gt` in `utils/scannet_subset.py` subtracts the offset in the same way, so a ground-truth
  pose that goes through both functions comes back unchanged. This can hide the difference.

Effect of `docker/suggested_fixes.patch` (3 places in `utils/evo.py`; Chamfer distance and IoU computed by the
authors' evaluation, which samples points at random, so the last digit changes from run to run):

| chair | mesh moved by | CD released, seed 1 / 2 | CD fixed, seed 1 / 2 | CD of the saved mesh | IoU import only | IoU fixed | IoU `docker/evaluate.py` |
|---|---|---|---|---|---|---|---|
| 7 | 0.145 / 0.146 m | 0.106 / 0.099 | 0.055 / 0.063 | 0.055 / 0.064 | 0.399 / 0.410 | 0.504 / 0.487 | 0.503 / 0.486 |
| 8 | 0.020 / 0.020 m | 0.060 / 0.061 | 0.063 / 0.065 | 0.063 / 0.065 | 0.526 / 0.522 | 0.552 / 0.538 | 0.549 / 0.539 |
| 9 | 0.108 / 0.108 m | 0.105 / 0.108 | 0.104 / 0.109 | 0.105 / 0.109 | 0.320 / 0.319 | 0.360 / 0.372 | 0.361 / 0.374 |
| 10 | 0.097 / 0.096 m | 0.062 / 0.064 | 0.060 / 0.057 | 0.060 / 0.056 | 0.550 / 0.532 | 0.598 / 0.626 | 0.597 / 0.629 |
| mean | 0.092 / 0.092 m | 0.083 / 0.083 | 0.071 / 0.073 | 0.071 / 0.074 | 0.449 / 0.446 | 0.503 / 0.506 | 0.503 / 0.507 |

The translation error changes too (mean 0.099 to 0.080 m, seed 1), but here no chair changes between "correct" and
"not correct". The patch was tested in a separate image with pytorch3d. It is not applied in the image of this branch.

### Other numbers of views

| run | stage | mean IoU | mean CD | CD better | pose correct | RESULT |
|---|---|---|---|---|---|---|
| 3 views, seeds 1, 2 | initial | 0.480 | 0.080 m | - | 1/4 | - |
| 3 views, seed 1 / 2 | final | 0.507 / 0.511 | 0.075 / 0.075 m | 3/4, 3/4 | 2/4, 2/4 | PASS, PASS |
| 1 view, seed 1 | initial | 0.365 | 0.151 m | - | 0/4 | - |
| 1 view, seed 1 (first computer) | final | 0.374 (0.375) | 0.135 m (0.132) | 3/4 | 0/4 (0/4) | PASS |

With 1 view the same 3 of 4 chairs start 158-178 degrees wrong and end 170-179 degrees wrong. With 3 views chair 9
gets worse in Chamfer distance too (0.098 to 0.109 / 0.108 m).

### Correlation of uncertainty and error (Table II)

`io_evaluate_scene_result` of the authors' `utils/evo_uncertainty.py`, unchanged, on the 3-view results, with the CPU.
Before the runs we decided to use only the chairs that pass the pose rule (chairs 7 and 8 in both seeds), and a limit
of 0.15 around the 0.749 of the paper ("Ours", 145 chairs). The function returns two values: the correlation over all
points, and over 100 bins of the error.

| threshold on the SDF | seed | all points: chair 7, 8, mean | bins: chair 7, 8, mean |
|---|---|---|---|
| 0.2 (default in the file) | 1 | 0.282, 0.521, 0.40 | 0.617, 0.892, 0.75 |
| 0.2 | 2 | 0.247, 0.551, 0.40 | 0.585, 0.861, 0.72 |
| none | 1 | 0.252, 0.565, 0.41 | 0.716, 0.511, 0.61 |
| none | 2 | 0.232, 0.524, 0.38 | 0.522, 0.521, 0.52 |

The value over all points does not meet the limit. The value over bins with threshold 0.2 does, but the paper does not
say which one it uses, and two chairs are too few to confirm or to doubt the table. Chairs 9 and 10, which fail the
pose rule, have lower values (0.07 to 0.29 over all points).

### Final test from a fresh clone

The branch was cloned again, the image was built again (only the base and the apt layer came from the cache), and the
data were downloaded again with the final
`docker/fetch_data.sh`. Demo with the default options (10 views, seed 1):

- First run: **FAIL**. Chairs 7 and 8 were not reconstructed (2 of 4), so L1 and L3 failed. `run_system.py` printed only
  "Optimization failure", because an `except` hides the reason. Another program had started at the same moment and the
  memory of the GPU was full (24.0 of 24.6 GB), so a lack of memory is the likely reason, but we have no message that shows it.
- Second run, same image and same limits: **PASS**, with the same values as seed 1 in the table above. Optimization took 44-109 s per chair.
