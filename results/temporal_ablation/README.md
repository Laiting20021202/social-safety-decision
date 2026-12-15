# Temporal memory retained more of the stationary shelf pouch

[Replay method and commands](../../research/temporal_ablation/README.md) · [Analysis history](../../research/temporal_ablation/protocol.md) · [Aggregate comparisons](contrasts.csv) · [Model and source checksums](versions.json)

On 15 December 2026, we replayed 9,620 synchronized pairs from the 80 enrolled
Isaac shelf visits. Under heavy projected chest obstruction, the fraction of
front mesh samples supported within 12.5 mm rose from **24.7% to 70.1%**.
Coverage increased in 70 of 70 eligible visits.
The 14.0-point gain after matching voxel counts
shows that retained cells were better located for this target.

## Full update sequence

Weights, paired exposures, proposals and calibration were identical. OFF reset
both memory states before every update. ON used both. Each row averages visits
equally after averaging eligible frames within visit. Change is ON minus OFF
in percentage points for rates and original units otherwise. Intervals are
exploratory paired visit bootstrap intervals with 10,000 draws.
Of 9,620 updates, 3,044 were light, 618 partial and 3,176 heavy.
The remaining 2,782 lacked an eligible blockage estimate and contribute
to the overall row only among these blockage comparisons.

| Measure | Pairs | Visits | OFF | ON | Change | 95% interval |
|---|---:|---:|---:|---:|---:|---:|
| Front support, overall (%) | 9,620 | 80 | 57.7 | 83.4 | +25.7 | [23.1, 28.1] |
| Front support, light (%) | 3,044 | 80 | 89.7 | 98.6 | +8.9 | [6.8, 11.1] |
| Front support, heavy (%) | 3,176 | 70 | 24.7 | 70.1 | +45.4 | [42.9, 47.9] |
| Heavy, equal voxel counts (%) | 3,176 | 70 | 24.7 | 38.7 | +14.0 | [13.0, 15.1] |
| Heavy, 6.25 mm tolerance (%) | 3,176 | 70 | 8.9 | 31.1 | +22.2 | [20.7, 23.7] |
| Heavy, current surface (%) | 3,176 | 70 | 24.7 | 24.7 | 0.0 | [0.0, 0.0] |
| Heavy, near-stock share (%) | 3,174 | 70 | 29.8 | 41.9 | +12.1 | [10.5, 13.8] |
| Heavy, off-surface cells | 3,176 | 70 | 146.8 | 467.9 | +321.1 | [307.3, 335.2] |
| Heavy, pouch IoU (%) | 3,176 | 70 | 0.74 | 3.04 | +2.29 | [1.79, 2.84] |
| Heavy, changed labels (%) | 3,176 | 70 | 0.498 | 0.442 | -0.056 | [-0.121, 0.012] |
| Hand box hit (%) | 5,403 | 80 | 51.20 | 51.52 | +0.31 | [-0.59, 1.25] |
| Hand hit given 2D proposal (%) | 4,256 | 80 | 56.20 | 56.55 | +0.35 | [-0.61, 1.30] |
| Hand box IoU (%) | 5,403 | 80 | 19.26 | 19.38 | +0.13 | [-0.29, 0.58] |
| Hand volume IoU (%) | 5,403 | 80 | 9.92 | 9.59 | -0.32 | [-0.60, -0.04] |
| Hand center error (mm) | 3,030 | 79 | 92.19 | 92.57 | +0.37 | [0.03, 0.71] |

**Geometry and learned features.** Geometry alone gave 70.1% front support in heavy
obstruction. Features alone gave 24.7%. The corresponding class-2 IoUs were
0.07% and 2.63%, compared with 0.74% for OFF and
3.04% for ON. The low absolute IoU limits claims about item geometry.
The RViz surface comes from the shared current measurement. Internal memory is
evaluated separately. Off-surface support may include neighboring objects.

**Time.** In 69 visits, adjacent heavy-obstruction observations separated by at
most one second spanned an average of 13.40 s. Requiring half the front
to be supported at both endpoints gave 1.33 s with OFF and
8.40 s with ON per visit, a gain of 7.07 s
(95% interval 6.18 to 7.97 s). These
are [summed intervals](seconds.csv). They need not be consecutive.

**Sampling.** The initial cap of 32 updates per visit produced a 60.6-point
gain in heavy obstruction. Full history at those same timestamps gave
45.6 points. Per-update decay makes this distinction important.
All 80 visits were therefore replayed at every eligible update after interim
inspection. The [heavy-minus-light comparison](obstruction_contrast.csv) uses only visits with
both conditions. The separate demonstration visits do not increase the sample size.

**Checks and limits.** All 162 sequence starts matched across the four branches.
The two schedules shared 2,480 scored exposure pairs with matching inputs and current
surfaces. On 4,506 recorded proposals the original worker and offline ON emitted
or omitted a hand box in agreement 4,394 times
(97.51%).
On 3,079 common single-box returns the median and 95th percentile center
discrepancies were 0.00 and 8.84 mm. This is an agreement check.
Hand accuracy uses the independently logged mesh, counting missed detections
as zero overlap. The replay does not establish an improvement in physical stopping,
grasping or collision avoidance.
