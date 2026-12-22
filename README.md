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
larger and offset — radar locates to about 1.4 m and measures neither height nor
orientation, so those are filled with constants.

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

Detection quality on `mini_val`, measured against the ground truth radar can
physically see, with classification ignored:

| match distance | precision | recall | F1 | position error |
|---|---|---|---|---|
| 2.0 m | 32.3% | 46.3% | 38.1% | 1.37 m |
| **4.0 m** | **43.4%** | **62.1%** | **51.1%** | 1.81 m |

It finds about three in five visible objects, and is right a little over 40% of
the time when it reports one. Against all annotations, 4 m precision is
**66.3%**: the radar-visible score counts a detection that matches an object
with no radar points as a false positive. Velocity error is **0.21 m/s** —
Doppler is what radar measures well, but only its radial part, so an object
crossing in front can look slower than it is, or even static.

Split by whether the ground truth is actually moving (its own measured velocity,
not its category — a parked car is not a mover and a walking pedestrian is), at
a 2 m match:

| | precision | recall | motion call correct |
|---|---|---|---|
| moving objects | 28.6% | 46.8% | 77.6% |
| static objects | 33.4% | 46.1% | **99.0%** |

It finds moving and static objects about equally well, but calls stationary
things right almost always while missing the motion of roughly one in five real
movers.

On the full official benchmark: **mAP 0.0067, NDS 0.0173, car AP 0.0667.** That
is low almost entirely because radar carries no semantic information — it cannot
tell a car from a pedestrian from a fence, so every detection is labelled `car`
and nine of ten classes score zero by construction. Removing classification from
the same nuScenes scoring code — every box collapsed to one class, scored
against all annotations — gives AP **0.067**, 10× the mAP. That is almost
exactly the car AP: the 10× is the ten-class average dividing car AP by ten, not
a better detector hiding underneath. (Against radar-visible annotations only,
the same single-class AP is 0.099.)

Other limits worth knowing: box height is a fixed 1.5 m and orientation is
inferred from the velocity vector (identity when stationary) — radar measures
neither; pedestrians are found but their motion is rarely right; there is no
tracking; and with only 10 mini scenes there is no true held-out set.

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
