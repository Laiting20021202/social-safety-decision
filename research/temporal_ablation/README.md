# Temporal memory on the OpenArm shelf recordings

[Paired results](../../results/temporal_ablation/README.md) · [Protocol and amendments](protocol.md)

The [four-method map comparison](map_comparison/README.md) reuses these recorded observations to measure fixed and moving pouch coverage. See the [paired geometric results](../../results/temporal_map_comparison/README.md).

This offline experiment asks what the system remembers about the **fixed shelf stock**
when the carried pouch passes in front of it. It also checks the moving hand.
Nothing publishes to ROS, moves an arm, or modifies the live A–F pipeline.

## Comparison

One frozen [MASt3R](https://arxiv.org/abs/2406.09756) RGB backbone, one calibrated
observation and the same trained scene and hand heads serve all four branches.
**OFF** starts both states from empty on each update. **ON** passes both states
forward. **Geometry** carries the four geometric channels alone. **Features**
carries the decoder state alone. The term MASt3R OFF in this study means the
project's single-update control. A separately trained or stock matcher would
also change heads and training. See [CUT3R](https://arxiv.org/abs/2501.12387)
for a different recurrent reconstruction design. No published benchmark scores
enter this comparison.

At each update the replay captures the unquantized current observation once and
uses the training code's memory update for each branch. A past hit decays by 0.97
per update or is cleared by fresh free-space evidence. Each recurrent branch
protects detected hand cells from entering static memory as in the recorded
worker. No branch sees future images, simulator geometry, contact or the route
decision. A new visit resets both states. The first prediction must agree in all
four branches before the run is accepted.

The original worker's scene packet selects measured points with `geometry[0] > 76`.
The decoder also receives the accumulated channel at index 15. Evaluate both at
the same threshold. The shared current surface is a structural control, so zero
difference there is expected. The full RViz view can still change via overlays,
class labels or tracking. The extra candidate check uses the runtime's 0.60
class-2 cutoff. Stored 8-bit probabilities round into bin 153 at the boundary.
We bound the count using bins ≥154 and ≥153, and the intersection over union
(IoU) using the least and most favorable assignment of the ambiguous bin.
Separate lower and upper summaries describe the endpoints. Differences of like
endpoints do not bound the difference itself.

## Data and analysis

* Use the 80 eligible Isaac Sim 4.5 visits, including unsuccessful attempts, with
  ten visits per side × intrusion condition × hand approach speed (1× or 2×).
  OpenArm transit is fixed at 1.5×. The original log has 82 attempts.
  Attempts 5 and 45 ended before visitor entry and were never enrolled.
  They have no intervention interval. Two demo bags remain separate.
* Select the union of saved cloud updates and logged hand inferences in the
  visitor interval, up to the recording end in eight visits without an exit stamp. Each update
  requires identical chest and wrist JPEG and CameraInfo stamps, and a nearest
  joint sample within 25 ms. Compute wrist pose with the saved URDF and FK.
  Six preceding updates initialize memory and are excluded from estimates.
  Replay the recorded half-resolution 2D proposals with the original ×2 scaling.
  Of 9,620 updates, 4,506 have recorded proposals. The remaining 5,114 are
  cloud-only updates. They cannot emit a hand box. We report all visible
  exposures and visible exposures conditional on proposals separately.
* `full` retains every eligible update. `sampled` retains at most 32 evenly spaced
  indices per visit. `full_matched` restricts the full sequence's outputs to those
  sampled timestamps. `check16` uses full updates in the first and last enrolled
  visit per cell. `demo` contains only the two independent demonstrations. The
  repeated analyses share visits. Never sum their sizes. The full extension and
  density checks followed interim inspection. See the dated protocol.
* After freezing predictions, reconstruct the three fixed closed mesh shells from
  the recorded print dimensions, deck height and scene placement in `x9_store.py`.
  Score the front 1,485 mesh vertices on the first pouch. Coverage is the fraction
  within 12.5 mm of at least one supported voxel center, with 6.25 mm as a
  sensitivity check. The stock prism encloses all three meshes with a 25 mm
  pad. Count support within 12.5 mm of any stock triangle and remaining support
  separately. Other physical surfaces can occur in this prism.
* For equal counts use the smallest active-voxel count of the four branches
  within the prism at that exposure. With N voxels, m near a reference vertex
  and k draws without replacement, expected support is 1 − C(N−k,m)/C(N,m).
  This controls evidence count locally without assuming independent vertices.
* Project the nearer moving-pouch samples into the chest camera. Heavy blockage
  means their 2D convex hull covers ≥50% of in-view reference vertices, light
  means <10%. The nearest physics sample must be within 65 ms and have a supplied
  pouch. Other frames stay in overall results. This proxy cannot establish
  invisibility in both cameras. The stock score is for stationary merchandise,
  not the moving pouch, grasp accuracy or physical clearance.
* Semantic IoU compares argmax class 2 with voxel centers inside any fixed pouch
  in the prism. Label change is the fraction of prism cells switching this
  binary label since the preceding update. A trivial empty mask can be stable.
  Neither score measures downstream identity matching or tracked box accuracy.
* Evaluate hand frames with simulator-visible vertices in at least one view.
  Select the best predicted axis-aligned box by IoU with the same-exposure mesh
  bounds. Missing boxes score zero for overlap and hit. A hit requires positive
  intersection. The separate volume IoU uses the closed hand mesh voxelized at
  12.5 mm. Center error is in mm on common OFF/ON returns only. No overlap
  measure establishes a physical collision. There is no counterfactual stopping
  or contact measurement in this open-loop replay.
* Average frames within visit then visits equally for each row. Use paired
  percentile intervals for ON minus OFF from 10,000 visit bootstrap samples
  (seed 20261215), with no multiplicity adjustment. Report counts per metric.
  Intervals describe variation across these repeated simulated visits. They do
  not measure transfer to a physical store. A within-visit contrast compares
  the gain in heavy versus light blockage for visits containing both.

## Reproduction

Use an isolated ROS 2 Humble / Python 3.10 shell with a CUDA GPU. The replay used
an RTX 4060 Ti, PyTorch 2.9.0+cu128 with SDPA and the PyTorch RoPE fallback,
NumPy 1.23.5, pandas 2.3.1, SciPy 1.15.3, trimesh 4.7.4, Rtree 1.4.1,
Pillow 12.3.0 and OpenCV 4.10.0. Assets and recordings remain local.
The `assets` hashes identify the files actually loaded. The nested `runtime`
entry describes the pinned live worker, including its CPU metadata patch.
This workstation replay uses the source live.py directly. It does not benchmark
Thor latency or promise bitwise agreement with the recorded live deployment.
The replay calls the frozen observation and metric scale functions directly.
It omits live communication, the worker's metric scale audit, packet rejection
and runtime reset logic. It resets at visit boundaries only.

Set `E` to a checkout of the recorded [runtime](https://github.com/Laiting20021202/social-safety-decision/tree/f3c23bd570709c15016b4837bfc93eb8e12fc86f),
`T` to the local openarm-temporal-mast3r package, `M` to the lab MASt3R-SLAM
tree with its MASt3R and DUSt3R dependencies, and `FISH` to the directory
containing the [pinned shell generator](https://github.com/Laiting20021202/social-safety-decision/blob/89a02d45f010582bb2d0d21edaf21b2682a445be/research/three_bag_imitation/thin_pouch/fish_geometry.py).
Set `HAND_WEIGHTS` to the calibrated hand-rgb-runtime.pt file.
`DATA` is the 2026-12-14 archive root containing the original Chinese trial table,
bag directories, device evidence, RViz logs and demo-hand-verification-20261215.
Use a fresh local `OUT` directory for each change of configuration. Commands
below run from this directory with assertions enabled.

```bash
source /opt/ros/humble/setup.bash
H="$E/hardware/retail_grasp"
A="$M/thirdparty/mast3r"
export PYTHONPATH="$H:$H/single:$E/research/field_reliability:$T/src:$A:$A/dust3r:$A/dust3r/croco:$FISH:$PYTHONPATH"
export OPENARM_LINK_SAMPLES="$T/config/openarm-samples.npz"
export OPENARM_RIG_FILE="$T/config/camera-calibration.json"
export OPENARM_RECON_RESULTS="$T/weights"
export MAST3R_WEIGHTS="$M/checkpoints/MASt3R_ViTLarge_BaseDecoder_512_catmlpdpt_metric.pth"
export HAND_WEIGHTS OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
python3 -m unittest -v test_ablation
python3 prepare.py "$DATA" "$OUT/inputs"
python3 prepare.py "$DATA" "$OUT/dense/inputs" --all-updates
for run in "$OUT" "$OUT/dense"; do
    python3 replay.py "$run"
    python3 score.py "$DATA" "$run"
    python3 diagnostics.py "$DATA" "$run"
done
python3 summarize.py "$OUT" --final
python3 audit.py "$OUT"
python3 duration.py "$OUT/analysis"
python3 recorded.py "$DATA" "$OUT"
python3 viewer.py "$DATA" "$OUT"
```

The audit checks all cold starts, JPEG and pose metadata matching across schedules,
and equality of the measured surface across the two schedules at shared timestamps.
The `analysis` directory contains the visit inventory, exposure manifest, per-frame
metrics, per-visit estimates, aggregate contrasts and audit. Source recordings,
weights, predictions, logs and individual image hashes stay outside Git.


The offline viewer requires Matplotlib and embeds only the two demo visits.
The time analysis sums consecutive heavy-blockage intervals up to one second
long with at least half the pouch supported at both endpoints. A visit with
no eligible interval is undefined. A visit with intervals but no supported
ones contributes zero. See the protocol for this exploratory definition.


The additional logged-output check compares whether the original worker and
offline ON branch returned a hand box on the same 4,506 proposal timestamps.
Its center distances use only exposures with exactly one box in each output.
This is an exposure-level replay consistency check. Hand accuracy uses the
independent mesh reference and a separate denominator.
