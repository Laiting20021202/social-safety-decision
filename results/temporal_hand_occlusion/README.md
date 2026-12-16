# OpenArm • Two-hand occlusion stress test

16 December 2026 · [Protocol and reproduction](../../research/temporal_ablation/hand_occlusion/README.md) · [Separate 80-visit analysis](../temporal_ablation/README.md)

**Temporal memory preserved the fixed shelf surface. It supplied no valid hand
localizations during the verified double blackout.** These two endpoints differ.
The 3D hand head requires current 2D evidence and excludes accepted hands from
the static map. The visible point cloud, internal geometric support and protective
stopping should be assessed separately.

## What the card obscured

Two simulated visitors reached from opposite sides, one hand per visitor.
These are four new live memory-on visits at a 100 mm trigger, hand approach
2×, arm transit 1.5×. The camera obstruction is an opaque, non-colliding USD
panel. Measured depth verifies its effect. These tests are exploratory and
separate from the earlier 80 visits. The paired comparisons below keep each
recorded exposure, calibration, detector proposal and model weight fixed.
The control resets both states per update. The other branches retain geometry,
learned features or both. The live controller runs only once per condition.

| Verified panel interval | Paired updates | Front OFF | Front ON | Equal count OFF | Equal count ON |
|---|---:|---:|---:|---:|---:|
| Delayed | 15 | 11.18% | 96.57% | 11.18% | 33.82% |
| Early | 22 | 3.16% | 80.42% | 3.16% | 18.27% |
| Offset, partial | 6 | 32.04% | 84.05% | 32.04% | 69.30% |
| All verified intervals | 43 | 9.99% | 86.56% | 9.99% | 30.81% |

The panel intersected at least ten depth-confirmed hand rays in one view. The
fixed-stock endpoint measures support within 12.5 mm of each of 1,485 known
front vertices. Updates are pooled across visits with weights proportional to the number of
eligible pairs, unlike the equal visit weights in the earlier study. The change was +76.58 percentage points, or +20.83
after equalizing local support counts. Geometry alone reproduced the ON
coverage. Features alone reproduced OFF. With the full support counts, at least
half of the front was supported in 43/43 ON updates and 0/43 OFF updates.
The camera view never acquires new measured pixels from this memory.

Additional support extended beyond the fixed products. The mean number of
supported voxels farther than 12.5 mm from stock rose from 85.7 to 449.0.
Other real surfaces can occupy this area. The fraction of support near stock (pooled near voxels divided by all support)
rose from 38.2% to 49.8%, while semantic stock IoU rose from 2.66% to 4.98%.
This experiment establishes no grasp-point tolerance or collision clearance.

## What happened to the hands

* In the delayed and early runs, 50 and 44 raw stereo exposures met the full
  two-hand, two-camera criterion. Neither camera reported a 2D hand proposal
  on any of the 94 pairs. There were 12 and 11 paired model updates within
  those intervals. OFF and ON both matched 0/46 hand observations at 3D box
  IoU ≥0.25. All 46 had zero overlap. The early trial included multiple
  disjoint hidden intervals.
* When the panel partly obscured a still-visible hand, any positive box
  overlap increased from 2/15 to 5/15 hand observations. Mean mesh IoU
  changed from 0.39% to 0.97%. Neither branch met 0.25 box IoU on any of
  the 15. Foreground overlap of any size is too permissive for localization.
* In the delayed case both hands had met the threshold together on five
  prior ON updates. The live F sweep initially detected a conflict with the
  carried pouch. The recorded stop flag cleared while both hands remained
  hidden. Feedback exceeded 0.03 rad/s 244 ms later, 746 ms before the last
  verified hidden exposure. A subsequent stop followed renewed visibility.
  These are recording times. The entire continuous hidden window spanned
  4.160 s on the recording clock and 0.575 s in the physics simulation.
* Even without the panel, the primary hand touched the payload before the
  first stop. Occlusion alone cannot explain the contacts. This challenge
  changes the scene, hand timing and workload relative to the 80 visits.
  Repeated frames do not provide independent trials. The OFF replay does
  not reveal how the physical trajectory would have changed.

## Actual live outcomes

| Schedule | Updates | Hand stop commands | First payload contact vs first command | Arm contact | Placement and return |
|---|---:|---:|---|---|---|
| Delayed | 33 | 2 | 4.37 s earlier | Yes | Aborted |
| Early | 30 | 0 | Contact without a hand stop | Yes | Aborted |
| Offset, partial | 92 | 1 | 0.79 s earlier | No | Completed |
| No panel | 88 | 1 | 1.03 s earlier | No | Completed |

The primary hand contacted the carried pouch in **all four** visits. Only
two completed placement and return. The two aborted visits ended after the
grip-width check failed. Three visits issued a hand-stop command and reached
a measured stop at least once. None satisfied contact-free stopping. These
are four different challenges with one observation each. Time differences
use the recording clock. A stop can follow an earlier collision and cannot
reverse it. An intersection of bounding boxes alone never counts as contact.

Nine recordings were retained. Five were setup attempts, including an early
1× pilot with real simulated hand contact before the panel entered and four
runs without a visitor trigger. One stopped during screen-capture setup.
Three waited during approach or lift. These attempts are kept in the
accounting table outside the four matched scenarios.

## Replay fidelity and timing

The four measured visits contained 1,412 raw paired exposures and 243
aligned model updates, excluding the six warm-up pairs per visit. On the
93 updates with proposals, replay ON agreed with the original worker on
whether a box was emitted in 90 cases. All coordinates and box order agreed
exactly in 46. Replay starts with a bounded warm-up and runs on the workstation.
It cannot exactly reproduce a continuously running Thor worker. During
simultaneous full occlusion, live output and both replay modes agreed on the
absence of new hand boxes.

The paired route check found 41 timely geometric hits with each setting.
Forty were shared. One changed from a hit to unresolved and one changed
in the other direction. Three no-box updates became resolved geometric misses.
The other classifications agreed. Neither the 150 updates without proposals
nor any other form of missing evidence is counted as a confirmed clear route.

All nine local bags comprise 614,602 messages in 41 SQLite splits. Two
compressed streams ended without a complete zstd trailer (the last split of
the delayed run and one split of an excluded setup attempt). SQLite size,
quick check and per-split message counts passed. The original files remain
unchanged and the separately recompressed copies decode to the same SHA-256.

## Evidence

[All attempts](attempts.csv) · [Exposure accounting](windows.csv) ·
[Full comparisons](comparison.csv) · [Route decision pairs](sweep_pairs.csv) ·
[Route cross-tab](shadow.csv) · [Runtime checks](audit.json) · [Split hashes](splits.csv)

The route comparison uses the recorded trigger sweep, corroborated progress
and the original worker finish time as an age proxy. Missing or unresolved
evidence cannot be read as a clear route. A stale geometric hit is not a fresh
count. The live commands, velocity and PhysX contact timings are independent
observations from the bags. The separate 450 ms carry is an offline check
only. Local raw evidence and the three-view reader remain outside Git.
