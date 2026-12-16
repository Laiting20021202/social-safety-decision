# Map comparison on fixed and moving shelf products

[Method and reproduction](../../research/temporal_ablation/map_comparison/README.md) · [Static averages](summary.csv) · [Paired changes](paired.csv) · [Examples](examples.csv) · [Motion averages](motion_summary.csv) · [Motion changes](motion_paired.csv)

On 16 December 2026, we compared four geometric maps on the same 80 Isaac
visits. **BGK covered the largest fraction of the fixed pouch under heavy
occlusion. Temporal MASt3R covered the largest fraction at the carried
pouch's new position.** The per-update map best separated the new and old
positions when both received equal weight.

## Fixed shelf stock

All entries are percentages. A front sample has support when a retained
voxel center lies within 12.5 mm. The obstruction fraction is the estimated
share of the front hidden by the carried pouch in the chest projection.
The second camera may still see it. Rates average frames within visit, then
visits equally. Bold identifies the highest value at the displayed precision.

| Measure | Updates / visits | Per update | OctoMap | BGK | Temporal |
|---|---:|---:|---:|---:|---:|
| Front, all updates | 9,620 / 80 | 57.7 | 99.6 | **>99.9** | 83.4 |
| Light, under 10% blocked | 3,044 / 80 | 89.7 | **>99.9** | **>99.9** | 98.6 |
| Partial, 10% to under 50% | 618 / 71 | 74.0 | **>99.9** | 99.9 | 97.4 |
| Heavy, at least 50% | 3,176 / 70 | 24.7 | 98.9 | **99.9** | 70.1 |
| Heavy, equal voxel counts | 3,176 / 70 | 24.7 | **44.1** | 39.9 | 38.7 |
| Heavy, 6.25 mm tolerance | 3,176 / 70 | 8.9 | 55.6 | **57.9** | 31.1 |
| Heavy, three-pouch surface F1 | 3,176 / 70 | 10.7 | 42.7 | **58.2** | 30.7 |

All updates include 2,782 without a valid blockage estimate. The same 70
visits had higher heavy coverage with Temporal than with a single update,
and lower coverage than with either external map. The paired differences
were +45.4 percentage points [43.0, 47.9], −28.8 [−32.7, −25.1] against
OctoMap and −29.9 [−33.8, −26.2] against BGK. Brackets show descriptive
95% paired visit bootstrap intervals from 10,000 resamples.

Counting points changes the comparison. Average occupied counts in the
stock region were 229, 1,445, 1,744 and 814 in table order. After matching
counts without replacement per frame, Temporal trailed OctoMap by 5.4
points and BGK by 1.2 points. The latter interval [−2.4, +0.2] includes zero.
The stock F1 combines the share of centers near any of the three meshes
and the fraction of all 8,454 mesh vertices covered. It penalizes overfilling
the region. Other objects can also lie in this region.

In the largest negative example, attempt 44, Temporal supported just 1 of
1,485 front samples and BGK supported all of them. The archived byte
control changed mean heavy coverage by less than 0.01 percentage points.
BGK coverage was 99.97% at a 1.5-voxel radius and 99.64% at three voxels.

## Carried pouch, exploratory extension

After seeing the fixed-stock results, we tested whether persistent maps
distinguish the two locations of the moving pouch. At each eligible update
we found the most recent earlier pose at least 75 mm away. Of 9,620 updates,
6,838 had matched physics for a supplied pouch, 4,479 had a qualifying
earlier pose, and 4,195 from 74 visits had enough separated samples at both
locations. The median paired displacement was 79.1 mm. These are repeated
measurements on the original visits.

| Measure (%) | Per update | OctoMap | BGK | Temporal |
|---|---:|---:|---:|---:|
| New-position coverage, higher is better | 65.9 | 58.6 | 3.5 | **68.6** |
| Old-position support, lower is better | 1.7 | 11.0 | **0.5** | 11.1 |
| Position score | **82.1** | 73.8 | 51.5 | 78.8 |

Temporal gained 2.7 percentage points [2.4, 3.1] of new coverage over the
per-update map and 10.0 [8.2, 11.9] over OctoMap. It retained more old
evidence than a single update. The position score averages new coverage and
one minus old support. Temporal trailed the per-update map by 3.3 points
[−3.9, −2.7] and exceeded OctoMap by 5.0 [4.1, 5.8]. Changing the minimum
displacement to 50 or 100 mm preserved the rankings for new coverage and
the position score. Samples at old locations can belong to other surfaces.
They are not necessarily false obstacles.

This comparison uses an existing cohort and a grid implementation of BGK.
It establishes neither a general method ranking nor an improvement in
grasping, stopping, live point-cloud visibility or physical safety. The
independent rerun matched all 80 packed map archives, all ten analysis
tables, the example pixels and support masks byte for byte. The initial ten unit
tests passed, including independent convolution and log-odds checks.

## What the shelf-placement system gains

[Same-update results](joint_summary.csv) · [Paired intervals](joint_paired.csv) · [Example from attempt 55](joint_example.csv)

OpenArm needs to compare the pouch it carries with stock already on the
shelf. We therefore joined the two coverage measurements on the **same**
4,195 updates from the 74 motion visits. Both targets met the half-surface
criterion more often with Temporal than with the per-update map. This is a
post hoc measure of the geometry available for such a comparison.
All table entries are means of within-visit rates with equal visit weights.

| Same-update criterion (%) | Per update | OctoMap | BGK | Temporal |
|---|---:|---:|---:|---:|
| New-position coverage | 65.91 | 58.60 | 3.52 | **68.62** |
| Fixed-front coverage on this subset | 40.61 | 99.29 | **99.94** | 76.79 |
| Both targets reach 25% | 36.20 | 70.71 | 5.40 | **75.73** |
| Both targets reach 50% | 18.95 | **60.67** | 2.65 | 54.59 |
| Both targets reach 75% | 5.21 | **48.68** | 0.52 | 30.07 |
| Mean of the lower coverage per update | 23.01 | **58.25** | 3.52 | 51.50 |

At 50%, Temporal gained **35.64 percentage points** [31.54, 39.79] over one
update, with 70 improving visits and four ties. It trailed OctoMap by 6.08
points [0.11, 12.20]. The ranking changes with the coverage threshold.
The heavy subset contained 3,042 eligible updates from 70 visits. There,
Temporal covered 82.37% of the new position. Its mean within-visit
two-target rate was 64.13%. Pooling frames instead gives 1,713/3,042
(56.31%) in this subset and 2,196/4,195 (52.35%) in all motion pairs. The thresholds describe sample coverage, not safe clearance.

## Why the fixed surface can disappear

[Offline retention diagnostic](retention.csv)

Every missing front sample during heavy blockage had previously been within
12.5 mm of a measured point in that visit, including warm-up. This does not
mean the previous point was a correct semantic detection. In an exploratory
replay on quantized inputs, keeping earlier hits without decay increased heavy
coverage from 70.08% to 88.85% but raised old-location support from 11.05%
to 16.14%. Removing both decay and free-space erasure gave 100% shelf
coverage and 26.10% old-location support. High coverage alone cannot show
that the map reflects the current scene. No deployment parameters changed.

The same-update analysis and the retention diagnostic also reproduced
exactly from an independent run. The expanded suite has eleven passing
tests, including shuffled timestamps, missing rows and duplicates.
