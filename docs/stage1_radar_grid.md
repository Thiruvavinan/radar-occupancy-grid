# Stage 1 — design rationale, update rules and evidence

Depth for anyone who wants it; the README is the two-minute version.

Numbers in §6 and §9 are from the current code (commit c8afa1d). The tables in
§5, §5b and §8 are kept as the record of how earlier choices were made; most
predate that commit, and each says so.

---

## 1. Coordinate convention, verified

ISO 8855: **x forward, y left, z up**. (ISO 8855 is the vehicle-dynamics axis
standard; other numbers sometimes cited for this are wrong.)

nuScenes' ego frame is documented as using it, but "documented" is not
"verified", and a silent rotation error would corrupt every downstream stage
while still producing plausible-looking plots. Two independent checks,
implemented in `radar/transform.py:verify_convention` and runnable with
`--verify`:

| check | result |
|---|---|
| cos angle between ego +x and direction of travel | mean **+0.9996**, min +0.9985 (38 frames) |
| RADAR_FRONT mounted at | x = **+3.41 m** (forward → positive x) |
| RADAR_FRONT_LEFT mounted at | y = **+0.80 m** (left → positive y) |

**No rotation correction is applied**, because none is needed. This was checked
before any transform code was written, not after results looked wrong.

## 2. Multi-radar time synchronisation

The measurement that justifies the module, over 202 keyframes of 5 scenes:

| sweep spread across the five radars | |
|---|---|
| median | **48.8 ms** |
| p90 | 65.4 ms |
| max | **73.3 ms** |
| max, expressed as ego travel at 15 m/s | **1.10 m** |

A metre of unmodelled displacement at 1 m cell resolution puts a static object
in the wrong cell, which is exactly what destroys accumulation. So each radar is
carried to the common frame through its own pose:

```
p_global = T_ego→global(t_radar) · T_sensor→ego · p_sensor
p_ref    = T_global→ego(t_ref)   · p_global
```

`T_ego→global(t)` comes from `EgoPoseInterpolator`:

- **translation**: linear interpolation between the bracketing poses
- **rotation**: **SLERP** on the quaternion — componentwise lerp of two
  quaternions leaves the unit sphere and gives a non-uniform angular rate,
  whereas SLERP traces the shortest arc at constant angular velocity
- **exact timestamps are returned untouched**, since interpolating onto a
  recorded pose only adds floating-point noise
- **outside the recorded range, clamp rather than extrapolate** — inventing
  motion we have no evidence for is worse than a stale pose

Poses are gathered per scene through `sample_data`, never from the global
`ego_pose` table, so poses from a different log can never be interpolated
against each other.

**Honest caveat.** nuScenes stores an ego pose at every `sample_data`
timestamp (verified: 100/100 records checked), median spacing 5.9 ms. So for
radar sweeps the lookup resolves exactly and SLERP is a no-op in practice. It is
needed for an arbitrary reference time, and it is what a production stack with
genuinely asynchronous sensors requires. Velocity uses `vx_comp`/`vy_comp` — the
ego-motion-compensated fields — not the raw radial velocity in rows 6–7.

## 3. The occupancy update rule

A log-odds binary Bayes filter. Each cell holds `l = log(p/(1−p))`, updated once
per cycle:

```
hit          (≥1 return in the cell):      l ← min(l + 0.847, +4.0)
miss         (no return, cell within 50 m): l ← max(l − 0.405, −2.0)
out of range (cell beyond 50 m):            l unchanged
```

from `p_hit = 0.70` and `p_miss = 0.40`; prior `p = 0.5`, so a fresh cell starts
at `l = 0`. Readout is the standard logistic `p = 1 − 1/(1 + e^l)`, bounding `p`
to [0.119, 0.982].

Why each piece:

- **Log-odds rather than probability** — evidence combines by addition, and `p`
  can never reach exactly 0 or 1 and freeze.
- **`|l_hit| > |l_miss|`** — a radar miss is weak evidence (occlusion, unlucky
  aspect angle, a low-RCS moment); a hit is comparatively strong.
- **The +4.0 clamp is load-bearing** — without it a wall seen for fifty frames
  needs fifty frames of misses to forget, long after leaving the sensor's view.
  The clamp bounds how much history a cell can hoard, keeping it revisable.
- **Within-cycle aggregation** — a cell catching five returns in one sweep is
  **one** observation. Counting five would let dense clutter manufacture
  confidence, which is precisely what the grid exists to prevent.
- **The miss update is not ray-cast free space.** A full occupancy grid traces
  each beam and marks everything in front of a return empty. Radar's angular
  resolution makes that region unreliable, so free space is never marked free,
  only un-reinforced. This under-uses the sensor and is a deliberate
  simplification.

Aging: deleted after 6 cycles (3 s) without a hit, below `l = −1.5`, or once
outside 1.2 × the active radius (the 1.2 is hysteresis, so a boundary cell is
not deleted and recreated on alternating frames).

## 4. Object-motion compensation (advection)

A world-anchored grid accumulates static objects well and moving ones not at
all: at 2 Hz a vehicle at 10 m/s crosses five 1 m cells between cycles, never
revisits one, and never reaches a second hit. So before each update **every**
cell is moved by `v·dt`. There is no static/dynamic branch: a stationary cell
has `v ≈ 0` and stays put on its own. Where two cells land on one square the
better-supported one survives.

The move is applied to a **continuous position** stored on each cell, not to the
cell centre. Each hit pulls that position toward where the cycle's returns
landed, and it is also what clustering and box centres use. Before commit
c8afa1d the cell was moved from its centre and snapped to the new square's
centre, which threw the remainder away: at `dt = 0.5 s` and 1 m cells anything
under 1 m/s never left its square, and a 1.5 m/s target moved 1 m per step
instead of 0.75 m.

An earlier version gated this on `|v| ≥ 0.5 m/s`, reasoning that advecting
static cells would inject velocity noise into the part of the grid that already
worked. It was removed on the strength of a measurement that could not have
shown a difference — see §5b.

## 5. Parameter selection

Resolution and the filter thresholds were chosen on **mini_train**. Not
everything was kept off the reporting split, though: the ablations in §5b and
the road-mask comparison in §8 were measured on **mini_val**, the split the
headline numbers are quoted on, so those choices are not fully held out.

Class-agnostic recall/precision at 4 m on mini_train, measured **before
c8afa1d**, when DBSCAN still weighted each cell by its confidence. That made
`min_samples` 1 behave as "at least two cells" and 2 as "at least three", so
read the `min_samples` column with that in mind:

| configuration | recall | precision | NDS |
|---|---|---|---|
| res 0.5 m, `min_samples` 2, `l ≥ 0.7` | 18.5% | 38.4% | 0.0001 |
| res 0.5 m, `min_samples` 1, `l ≥ 0.4` | 42.6% | 24.9% | 0.0096 |
| **res 1.0 m, `min_samples` 1, `l ≥ 0.4`** | **44.4%** | 23.7% | **0.0121** |

`min_samples` re-measured on the current code, mini_train, radar-visible ground
truth, 4 m match:

| `min_samples` | detections | recall | precision | F1 | single-class AP | NDS |
|---|---|---|---|---|---|---|
| **1** | 6514 | **63.1%** | 42.6% | **50.9%** | **0.094** | **0.0141** |
| 2 | 2580 | 38.3% | **63.8%** | 47.9% | 0.066 | 0.0132 |

Two findings worth stating:

- **`min_samples = 1`** lets a single confident cell stand alone as a
  detection. Until c8afa1d it did not: confidence was passed to DBSCAN as a
  sample weight, `p` is capped at 0.982, so a lone cell never reached a weight
  of 1 and was always labelled noise. With that fixed, 1 versus 2 is a straight
  trade — 1 raises recall from 38.3% to 63.1% and costs 21 points of precision.
  F1 and AP both favour 1, so it stays. Radar is sparse enough that a cell which
  already cleared the log-odds and hit-count bars is real evidence; noise
  rejection belongs in that filter, not in DBSCAN.
- **A 0.5 m grid was slightly worse than 1.0 m.** Finer cells mostly split
  evidence that should have accumulated together. Measured before c8afa1d and
  not re-measured since.

## 5b. How much motion-awareness does the pipeline actually need?

Velocity is attached to every cell and every object, so `is_moving` is a derived
property (`speed > 0.5 m/s`), stored nowhere. The fair question is whether the
*pipeline* needs a static/dynamic distinction at all, or whether velocity alone
suffices. Measured on mini_val at a 4 m match, before c8afa1d, so the absolute
numbers are stale and the split was not held out (§5); they are kept as the
record of why the mechanisms were removed.

Measured with all three mechanisms still present, so the rows below describe
the state *before* the two removals:

| | precision | recall | motion call |
|---|---|---|---|
| all three present | 56.6% | 35.3% | **94.7%** |
| without the per-cell hit rule (`min_hits_dynamic = 2`) | 58.9% | **31.5%** | 94.5% |
| without the DBSCAN motion split | 57.0% | 35.8% | 94.0% |
| without either | 58.6% | 31.6% | 94.5% |

Two of the three motion-aware mechanisms were **removed as a result**:

- **The DBSCAN motion split earned nothing.** It existed so a car passing parked
  cars would not merge with them; measured, it costs 0.5 points of recall to buy
  0.7 points on the motion call. Checked with road masking off as well, in case
  the mask had made it redundant — it had not; the split was simply never
  pulling its weight. Gone.
- **The advection gate was removed, but not on valid evidence.** Advecting only
  cells above 0.5 m/s versus advecting every cell gave identical results
  (56.7% vs 56.6% precision). But cells then snapped to their centre after each
  move (§4), so a cell below 0.5 m/s moved under 0.25 m per step and never left
  its square, gated or not — the test could not have shown a difference. Every
  cell now moves by `v·dt`, which is the simpler rule; whether a gate would
  matter with continuous positions has not been measured.

What survives is **`min_hits_dynamic`**, and it is worth being precise about
what it is: not a classification, but a rule about *evidence*. A cell carrying a
coherent ground-referenced velocity is admitted on one observation rather than
two, because a moving target is structurally harder to observe twice in the same
place and a consistent Doppler reading is itself corroboration that clutter does
not produce. It buys 3.8 points of recall for 2.3 of precision.

Note also that the motion call sits at ~94.5% in *every* configuration above —
it barely depends on any of this machinery, because it comes from current-frame
Doppler regardless. That is the real answer to "why classify at all": mostly you
should not, and the pipeline now does so in exactly one place.

## 6. Why the official mAP is ~0, in detail

This was diagnosed rather than assumed, because "our mAP is low" is not an
explanation.

**Cause 1 — the class mapping.** With the intuitive velocity rule
(moving → `car`, static → `barrier`), mini_val contains **zero `barrier` GT
boxes**, so all 619 static detections were unmatchable by construction, and only
117 moving detections could score at all against 2056 GT cars — a ceiling of
5.7% recall. Switching to "everything is a `car`" is not metric-gaming: a parked
car *is* a car, and with no semantic information the maximum-likelihood class is
the most common one.

**Cause 2 — nuScenes' recall floor.** `calc_ap` clips recall below
`min_recall = 0.1` and precision below `min_precision = 0.1`. Measured directly
from the devkit's own `accumulate`, the earlier configuration reached precision
> 0 only up to recall **0.100** at the 4 m threshold and 0.080 at 2 m — landing
exactly on the cliff edge, so AP evaluated to exactly 0. Relaxing the filter
(section 5) lifted recall above the floor and AP became non-zero, if still
small.

So the ~0 mAP is two things stacked: 9 of 10 classes structurally absent, and a
car AP that is genuinely low for a classical detector. Learned detectors on this
benchmark reach mAP ≈ 0.5–0.6; a non-learned radar-only baseline reaching
`car AP = 0.067` on mini_val is the honest number, not a bug.

**What the TP errors say.** The velocity error on car (AVE) is
**0.164 m/s** — Doppler is the one quantity radar measures precisely, and it
shows. mASE 0.969 and mAOE 1.081 rad are near their worst possible values,
which is expected: size is a cluster extent with a hardcoded 1.5 m height, and
orientation is yaw-from-velocity with identity when static.

## 7. Detection field provenance

| field | source | honest status |
|---|---|---|
| translation x, y | confidence-weighted centroid of the cluster's cell positions | measured |
| translation z | **0.0** | placeholder — radar does not resolve height |
| size w, l | cluster extent across and along the heading, plus one cell, floored at 1.5 m | weak estimate |
| size h | **1.5 m** | hardcoded constant |
| rotation | yaw from velocity; identity when static | derived, not measured |
| velocity | mean compensated velocity of the **current** cycle's returns | measured, and good |
| score | mean occupancy probability of the cluster's cells | derived |
| class | single-label rule | not classification |

Velocity deliberately comes from the current cycle, not the grid's running mean:
a running mean lags and would report a stopped vehicle as still moving, and
braking is exactly when a downstream consumer needs the truth.

## 8. Road masking trade-off

`drivable_area`, `road_segment` and `lane` polygons are loaded once per map
location and indexed with an STRtree; cells whose global centre falls outside
are dropped before clustering.

**How aggressive it is:** only **17.1% of radar returns** fall on the drivable
surface, so roughly two thirds of detections are removed. Measured on mini_val
(not held out, see §5) and before c8afa1d:

| | mask off | mask on |
|---|---|---|
| detections | 2601 | 864 |
| precision @ 4 m | 24.6% | **56.6%** |
| recall @ 4 m | **46.1%** | 35.3% |
| precision @ 2 m | 17.1% | **44.2%** |
| recall @ 2 m | **32.2%** | 27.5% |
| car AP | 0.0119 | **0.0326** |
| mAP | 0.0012 | **0.0033** |
| NDS | 0.0148 | 0.0158 |

Precision more than doubles, car AP nearly triples, and it costs **10.8 points
of recall at 4 m**. That recall is not noise being removed — it is real objects
off the drivable surface: pedestrians on pavements, cyclists on bike paths, cars
parked half on a kerb. The filter is defensible for a ground-vehicle-focused
baseline and is on by default because the official metric prefers it, but the
lost recall is a real cost, not a rounding error.

Correctness was sanity-checked before trusting the numbers: the ego vehicle's
own position lands on the drivable area in 20/20 frames, and the same positions
shifted 300 m land on it 0/20 times. Masking costs ~7 ms per frame.

Requires the map expansion pack at `maps/expansion/*.json`; the module detects
its absence and disables itself rather than failing.

## 9. Detailed results

mini_val, current code, classification collapsed to one class, from
`outputs/stage1/detection_only_metrics.json`. Matching is nuScenes' own:
detections sorted by score, each taking the nearest unclaimed ground truth
within the match distance. The README quotes recall against radar-visible
objects and precision against all annotations, and explains why.

Two ground-truth sets. *Radar-visible* keeps annotations with at least one
radar point: what a radar-only pipeline could in principle find. *All* keeps
every eval-eligible annotation. Against the radar-visible set, a detection on a
real object that happened to have no radar points counts as a false positive,
so precision there is understated.

| ground truth | match | precision | recall | TP | FP | FN | position error |
|---|---|---|---|---|---|---|---|
| radar-visible | 2 m | 32.3% | 46.3% | 594 | 1244 | 690 | 1.37 m |
| radar-visible | 4 m | 43.4% | **62.1%** | 797 | 1041 | 487 | 1.81 m |
| all | 2 m | 47.6% | 24.9% | 874 | 964 | 2640 | 1.32 m |
| all | 4 m | **66.3%** | 34.7% | 1218 | 620 | 2296 | 1.77 m |

**Moving vs static**, at a 2 m match. Ground truth is split by its own measured
velocity (> 0.5 m/s), not by category: a parked car is static and a walking
pedestrian is moving. A detection's motion call is right when its own speed
agrees.

| ground truth | | precision | recall | motion call correct |
|---|---|---|---|---|
| radar-visible | moving | 28.6% | 46.8% | 77.6% |
| radar-visible | static | 33.4% | 46.1% | **99.0%** |
| all | moving | 41.9% | 20.1% | 65.8% |
| all | static | 49.3% | 26.5% | **98.8%** |

It finds moving and static objects about equally well, calls stationary things
right almost always, and misses the motion of about one in five radar-visible
movers.

**Velocity error** (nuScenes `vel_err`, 2 m match): **0.21 m/s** against
radar-visible objects, 0.24 m/s against all. Two cautions. About 80% of matched
objects are static, which flatters the average. And Doppler measures only the
radial part of velocity, so an object crossing in front can look slower than it
is, or even static.

**AP.** Official: mAP 0.0067, car AP 0.0667, NDS 0.0173. With every box,
predicted and ground truth, collapsed to one class, the same nuScenes scoring
code gives single-class AP **0.067** against all annotations and 0.099 against
radar-visible ones. The first is 10× the mAP but almost exactly the car AP: the
10× is the ten-class average dividing car AP by ten, not a better detector
hiding underneath.
