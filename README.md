# Radar Occupancy Grid

Object detection from automotive radar on nuScenes, without machine learning.

Five radars are time-synchronised into one point cloud, accumulated over frames
into a bird's-eye occupancy grid where each cell holds a probability that
something is really there, then clustered into 3D boxes and scored with the
official nuScenes `DetectionEval`.

---

### Detections vs ground truth, in the camera

![camera](outputs/stage1/scene-0103/camera_016.png)

Amber is nuScenes ground truth, teal and red are what the radar found (red =
moving, labelled with its speed). The boxes land on the right vehicles but are
offset, and most are smaller than the real vehicle — radar locates objects to
about 1.8 m and measures neither height nor orientation, so those are filled
with constants.

### The same frame, bird's-eye

<img src="outputs/stage1/scene-0103/frame_016.png" alt="BEV" width="420">

Ego frame: forward is up and left is left, 150 m ahead and behind and 50 m to
each side. The dashed circle is the 50 m grid / evaluation range. Grey squares
are accumulated grid cells, amber dashed are annotations, teal and red are
detections (red = moving, arrow = one second of travel). Boxes are drawn at
their reported heading; a stationary detection has no measured heading, so it
appears as a square turned by the car's own heading.

---

## Results

Detection quality on `mini_val`, with classification ignored:

| | result | measured against | match |
|---|---|---|---|
| recall | **62%** (797 / 1,284 found) | radar-visible objects | 4 m |
| precision | **66%** (1,218 / 1,838 correct) | all annotations | 4 m |
| position error | 1.8 m | radar-visible objects | 4 m |
| motion call correct | **99%** static / **78%** moving | radar-visible objects | 2 m |

Recall counts only objects the radar returned at least one point from, since a
radar-only detector cannot find an object it never saw. Precision counts against
all annotations, because a detection on a real object is correct even when that
object happened to have no radar points, and the radar-visible set would count
it as a false positive.

At a stricter 2 m match, recall is 46% and precision 48%.

On the official nuScenes benchmark the score is **mAP 0.0067** (car AP 0.067).
Radar carries no semantic information — it cannot tell a car from a pedestrian
from a fence — so every detection is labelled `car`, the other nine classes
score zero by construction, and mAP is car AP averaged over ten classes.

Other limits worth knowing: box height is a fixed 1.5 m and orientation is
inferred from the velocity vector (identity when stationary) — radar measures
neither; Doppler measures only the radial part of velocity, so an object
crossing in front can look slower than it is, or even static; there is no
tracking; and with only 10 mini scenes there is no true held-out set.

Full tables, both object sets at both match distances, the moving/static split,
velocity error and single-class AP:
[docs/stage1_radar_grid.md §9](docs/stage1_radar_grid.md#9-detailed-results).

## Run it

nuScenes mini goes in `v1.0-mini/` at the repo root, with the map expansion pack
unpacked into `v1.0-mini/maps/expansion/`.

```bash
python -m venv .venv
.venv/Scripts/python -m pip install -r requirements.txt
.venv/Scripts/python -m pip install --no-deps nuscenes-devkit

python scripts/run_stage1.py --verify        # coordinate + timing checks
python scripts/run_stage1.py --viz-every 8   # full pipeline + official eval
python eval/run_detection_only_eval.py       # detection judged without classification
```

```
scripts/run_stage1.py
 └── radar/ingest.py          load 5 radars
     radar/sync.py            SLERP ego-pose interpolation per radar timestamp
     radar/transform.py       sensor → ego → global
     radar/road_mask.py       drop cells off the drivable area
     radar/occupancy_grid.py  accumulate: hits, decay, aging, P(existence)
     radar/cluster.py         DBSCAN over cells
     radar/objects.py         clusters → nuScenes-format boxes
```

How it works and why each parameter is what it is:
[docs/stage1_radar_grid.md](docs/stage1_radar_grid.md).

Data: nuScenes. Caesar et al., *nuScenes: A multimodal dataset for autonomous
driving*, CVPR 2020.
