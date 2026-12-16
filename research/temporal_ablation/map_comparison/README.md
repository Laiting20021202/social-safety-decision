# Four map updates on the same MASt3R observations

[Results](../../../results/temporal_map_comparison/README.md) · [Static design](protocol.md) · [Motion extension](motion_protocol.md) · [Same-update test](joint_protocol.md) · [Forgetting check](retention_protocol.md) · [Source replay](../README.md)

We compare how a robot remembers a shelf when a moving pouch blocks the
chest camera. Each method uses the same two-camera MASt3R evidence. The
comparison starts **after** reconstruction and tests geometric map updates.
It does not compare camera backbones, semantic detectors, hand localization
or motion controllers. It requires no robot, running simulator or ROS graph.

## Common input and alternatives

Each of the 80 enrolled visits starts from empty state and contributes six
warm-up pairs. The next 9,620 pairs across visits supply the scores. Both RGB
files per pair are checked against the original manifest. Failed visits remain
in scope. The two attempts before visitor entry remain outside this cohort.
The arm transit rate was fixed at 1.5×. The 1×/2× factor was visitor speed.

* **Per update** uses the current 8-bit surface channel of the project's
  frozen [MASt3R](https://arxiv.org/abs/2406.09756) replay. It carries no history.
* **OctoMap** uses the [official library, version 1.9.7](https://github.com/OctoMap/octomap/blob/v1.9.7/octomap/src/AbstractOccupancyOcTree.cpp)
  with [Hornung et al.](https://doi.org/10.1007/s10514-012-9321-0)'s recursive
  log-odds update. One leaf represents one cell. The probabilities for a hit,
  a miss and the occupied threshold are 0.7, 0.4 and 0.5. No rays are regenerated.
* **BGK** uses our dense-grid implementation of Bayesian generalized kernel
  inference from [Doherty et al.](https://doi.org/10.1109/ICRA.2017.7989356),
  equations 3–6 and 9–10. The grid, radius and selection thresholds are
  adaptations for this study. This is not the authors' complete mapping system.
* **Temporal MASt3R** uses the archived geometric memory from the production
  update in the full replay, thresholded like the current channel. Prior
  evidence decays by 0.97 per update and fresh free space can clear a cell.
  The comparison concerns the geometry channel. It does not separately
  attribute gains to a learned decoder or to the entire temporal network.

Each external map updates a 48 × 64 × 32 grid from current hit and free
labels with the same timestamp as the original update. Rasterization and
the causal hand exclusions are shared. A protected **destination** cell
contributes to the current readout but keeps its prior state for the next
update. BGK may still spread evidence to neighbouring destination cells.
Both external methods see the same ON mask, so this is a controlled back-end
comparison. They are not independent end-to-end deployments. The original
temporal update used floats. Repeating it on quantized inputs checks the
effect of that difference. See the protocols for all gates and sensitivities.

## Reproduction

Follow the [full replay setup](../README.md#reproduction) and produce its
dense predictions and analysis/exposures.csv first. Keep that environment
and the original DATA and OUT paths. Use a separate, empty comparison output
directory, not the previous replay output. From this directory run with
Python assertions enabled and liboctomap-dev 1.9.7 installed.

```bash
export PYTHONPATH="$PWD:$PWD/..:$PYTHONPATH"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export MAP_LIB="$COMPARISON/fusion.so"
mkdir -p "$COMPARISON"
g++ -O3 -std=c++17 -Wall -Wextra -shared -fPIC fusion.cpp -o "$MAP_LIB" $(pkg-config --cflags --libs octomap)
python3 -m unittest -v test_maps test_ablation
python3 predict.py "$OUT/dense" "$COMPARISON"
python3 evaluate.py "$OUT" "$DATA" "$COMPARISON"
python3 motion.py "$DATA" "$COMPARISON"
python3 joint_support.py "$COMPARISON"
python3 retention.py "$OUT" "$DATA" "$COMPARISON"
python3 panels.py "$OUT" "$DATA" "$COMPARISON"
python3 report.py "$THESIS/fonts/english" "$COMPARISON"
```

The PDF step creates OpenArm_Method_Comparison.pdf on the 4,195 common updates and OpenArm_Method_Detail.pdf with the broader shelf cohort and failure case. It uses ReportLab, the thesis's Times New Roman fonts and system
Liberation Sans. Other steps use the existing replay environment. The
validated run used NumPy 1.23.5, SciPy 1.15.3, pandas 2.3.1 and trimesh 4.7.4.
The raw replay requires the original private bags and frozen model assets.
The small CSVs alone cannot regenerate a map.

## Interpretation and audit trail

The predictions are packed in time order under maps/ before evaluation.
The manifest records per-visit hashes. The scorer reconstructs the fixed
shelf once after checking all 80 devices have identical print dimensions and
deck height. It checks front hits, near-stock and off-surface counts exactly
against every previously saved per-update and temporal measurement.

The analysis directory contains exposure and visit scores, eligibility flow,
paired contrasts and plot selections. Near-share excludes empty predictions.
F1 uses zero for empty predictions. In the count control, two heavy updates
have a zero common budget. The static examples minimize the sum of absolute
differences to the four visit means within each stratum. A separate row keeps
the largest temporal shortfall. The motion example uses the corresponding
criterion across both old and new coverage for all four methods. The dots
on each raw JPEG project the evaluation samples into the chest view. They
can mark a hidden item. They do not imply reconstructed RGB texture.

The sensitivity arms bgk_1p5 and bgk_3 change the kernel radius in voxels.
temporal_bytes replays the temporal update from the archived bytes. Their
scores remain separate. Only primary branches share the equal-count budget.
In paired CSVs, delta is temporal minus comparator in the original units.
Higher and lower_count count signs, regardless of which direction is preferred.


## Additional checks after the initial comparison

For [joint support](joint_protocol.md), each observation must match by
visit, current nanosecond timestamp and method. Exactly one row for each
method must exist at each time. Use the 75 mm motion cohort for both
targets. The fixed-stock rate on this subset differs from the standalone
9,620-update static study. An example chosen by the eight marginal coverage
means shows both arrays of evaluation points over the same chest image.

For the [forgetting check](retention_protocol.md), keep the saved current
evidence fixed and vary only per-update decay and explicit erasure in
offline copies of the 8-bit geometric update. The default must reproduce
every packed byte-control map including warm-up. The original production
maps remain unchanged. The diagnostic directory contains per-sample,
per-visit and summary files. The column named lost_after_seen is the share
of all shelf-front samples with prior support but no present support.
None of these geometric thresholds is a deployment setting.
