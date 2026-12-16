# Two hands behind one object

[Results](../../../results/temporal_hand_occlusion/README.md) · [Protocol](protocol.md) · [Parent paired replay](../README.md)

This is a controlled visibility stress test in the X9 shop. It separates
recognizing a moving hand from remembering a fixed shelf. Two animated shoppers
each reach with one hand. The primary visitor approaches from the right on the
inside script. The second approaches from the left on the outside script. A
rendered opaque card moves through both sight lines. It has no collision body
and can intersect other rendered objects. Only the hands, robot, products and
shop participate in the original physics. Depth, panel coordinates and hand
meshes stay on the audit side of the Isaac device.

The workstation runs the historical application, both RGB streams, MoveIt,
RViz and the recorder. The normal worker computes on Thor. All bags and audit
files stay local. This experiment changes the Isaac stimulus only. It does not
install a controller, change safety thresholds or run on hardware.

## Reproduce the stimulus

Use the lab's Docker, X11, ROS 2 Humble, Thor and X9 setup. The pinned revision
runs Isaac Sim 4.5. From this directory, set `SITE` to the existing asset
checkout, `DEVICE` to a new detached checkout path and `OUT` to a new local
output directory. Run one experiment at a time. The runner checks local domain
198, the A–F reference hash, service ownership, input hashes and available space.

```bash
pin=f3c23bd570709c15016b4837bfc93eb8e12fc86f
git worktree add --detach "$DEVICE" "$pin"
python3 instrument.py "$DEVICE"
mkdir -p "$OUT"
source /opt/ros/humble/setup.bash
export ROS_DOMAIN_ID=198 ROS_LOCALHOST_ONLY=1 RMW_IMPLEMENTATION=rmw_fastrtps_cpp
export FASTRTPS_DEFAULT_PROFILES_FILE="$DEVICE/hardware/retail_grasp/sim3d/grasp-loopback.xml"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python3 run_scene.py "$DEVICE" "$SITE" "$OUT" screen_late late dual
python3 run_scene.py "$DEVICE" "$SITE" "$OUT" screen_early_r2 early dual
python3 run_scene.py "$DEVICE" "$SITE" "$OUT" screen_partial partial dual
python3 run_scene.py "$DEVICE" "$SITE" "$OUT" screen_clear_r2 clear dual
```

The measured gripper crosses base x = 100 mm on a checked carry. Both visitors
enter at 2× approach speed. Transit is 1.5×. The late and offset card starts at
0.75 simulation seconds, traverses in 0.43 s, holds until 1.68 s and retracts.
Early starts at 0.02 s and holds until 1.40 s. The no-card control uses the
same trigger and visitor scripts. Keep failures. The deployed model stays ON
throughout live data collection. Different runs may diverge in timing and
contacts. Only the OFF/ON contrast on the same recorded updates is paired.

## Replay sealed evidence

Use the Python and model environment from the [parent study](../README.md).
Set `HERE` to this directory and `AUDIT` to the original archive folder
containing `isaac_hand_sweep_ground_truth.py` (SHA-256
`fa83ef6778bf0106fd9274f7469fe5e4734e5301f750a30f08900d66fb9b49e6`).
Only its recorded progress helpers are used. The historical runtime itself
must be clean for the offline analysis. Both RGB streams must supply calibration
and frame timestamps.

```bash
export PYTHONPATH="$HERE/..:$AUDIT:$PYTHONPATH"
python3 pack.py "$OUT" 4=screen_late 6=screen_early_r2 7=screen_partial 9=screen_clear_r2
python3 validate_bags.py "$OUT"
python3 ../replay.py "$OUT"
python3 evaluate.py "$OUT"
python3 events.py "$OUT"
python3 tables.py "$OUT"
python3 viewer.py "$OUT"
python3 -m unittest -v test_occlusion test_ablation
```

On the archived dataset also run `pack.py` with `1=dual_late 2=late2
3=late_2x 5=screen_early 8=screen_clear` before validating. These are setup attempts. The
first was a 1× reach at 140 mm with contact before the late card appeared.
The other four ended during setup or waiting for clearance. No pre-entry
case can count as a successful detection. Keep the original compressed splits.
If a trailer is incomplete, the pinned decoder checks SQLite size, integrity
and message count before `validate_bags.py` writes a separately compressed
copy. It checks the decoded bytes again. An inconsistent split fails the run.

## Endpoints and boundaries

* A frame means one synchronized chest and wrist exposure. The raw audit uses
  all exposures with mesh truth. The model sample uses the union of real cloud
  and hand-worker updates with matching RGB and calibration, joint state within
  25 ms, six preceding warm-up pairs and explicit detector evidence. An empty
  worker log alone cannot establish an empty 2D result. Match the original
  2D detector messages by exact stamp. Reset both branches between visits.
* The [visibility test](visibility.py) casts a ray to each projected mesh vertex,
  intersects the world-space panel bounds and compares first intersection
  depth with the camera's measured optical depth. The raw projection uses
  the RTX center before the principal-point remap. Require ≥10 projected
  vertices, ≥95% panel-depth matches within 6 mm and no visible hand pixel
  within 12 mm in each view. Simultaneous double occlusion requires all four
  hand-view tests at the same exposure. A smaller verified mask requires
  ≥10 depth-matched vertices on at least one hand in one view. A partially
  visible hand also needs ≥3 visible pixels. Out-of-view hands stay separate.
* Apply the parent study's identical four settings. Missing boxes score zero.
  Maximize total paired 3D bounding-box IoU by one-to-one assignment, then
  threshold at 0.25. The mesh-volume IoU uses the same assignment, wrist
  closure and 12.5 mm voxelization. The optional carry450 row reuses only
  a preceding nonempty ON output for ≤450 ms of recorded time. It has no
  authority to command or release the arm.
* The stock endpoint measures the nearest supported voxel to each of 1,485
  fixed front vertices. A hit is within 12.5 mm. Use the smallest in-prism
  support count among the four branches for the equal-count expectation.
  Count evidence beyond 12.5 mm of every fixed stock triangle separately.
  It may include other real objects. Semantic IoU uses the predicted class-2
  mask against fixed mesh interiors. Front coverage alone cannot validate a
  grasp point, live cloud completeness or collision clearance.
* The offline [route comparison](shadow.py) checks the archived route SHA and
  verifies forward kinematics at seven knots. It uses the pinned F box and
  occupancy checks, conservative progress from measured feedback and an
  earlier corroborating controller reference. Unconfirmed or superseded
  progress is unknown. Worker finish age is a shared timing proxy. It cannot
  infer alternative dispatch times, holds or braking. Unlogged, unresolved,
  stale and missing-box cases remain distinct from a geometric miss.
* Live command times use rosbag receipt of the hand-stop boolean. Settling
  requires all 14 arm speeds ≤0.03 rad/s for ≥100 ms with gaps ≤45 ms.
  Contacts use PhysX hand-link pairs against the carried pouch or robot.
  Box overlap alone never counts. Elapsed wall time and physics time are
  separate. The hand experiment ends at visitor exit or the last measured
  exposure on an aborted run. The task outcome uses the entire recorded run.

The local reader embeds original JPEGs. The left shoulder is shown only when
the same stamp exists. The fixed-pouch support maps use mesh vertices and
the frozen replay masks. The maps visualize the audit geometry.
