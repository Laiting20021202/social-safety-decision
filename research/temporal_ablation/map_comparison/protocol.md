# Same observations, different spatial memory

Design dated 16 December 2026, before scoring the two new comparators.
This exploratory extension reuses a cohort with known single-update and
temporal results. It is neither an independent replication nor a held-out test.

**Forecast.** Temporal memory should preserve more of the front face than a
single observation. OctoMap and a Bayesian kernel map can accumulate even
more evidence. They may retain misplaced points after the moving pouch passes.
Which rule best balances coverage and location is open.

**Inputs.** Use every ordered, synchronized update in the 80 enrolled Isaac
visits from the [full replay](../README.md), including failures. Initialize each
map from empty per bag, process the same warm-up frames, and score only the
9,620 subsequent updates. No new training, future frames, robot runs or
simulation labels in any map. Use the saved current surface, free space,
and the same causal hand write mask from the frozen ON branch. Read each
map before protecting hand cells from persistent writes. No method may
select frames based on its answers.

**Methods.** Use the archived single-update and temporal geometry channels
at byte value >76. For both external rules give one observation per cell and
update on the identical 12.5 mm lattice. A hit is >76. A miss requires explicit
free space and surface <31 (byte approximation of 0.12). Ignore other cells.

* Use OctoMap 1.9.7 leaf updates with library defaults and no ray retracing.
* Implement the BGK occupancy equations from Doherty et al. (2017) on the
  same finite grid. Fix symmetric Beta prior 0.001, kernel scale 10 and
  compact support of two voxel widths. Declare occupied for a posterior
  mean >0.5 and variance <0.05. The radius and decision gates are study
  choices. Check radii 1.5 and 3 voxels. These are sensitivities, not
  alternative winners. Do not claim to run the original robotics stack.
* As a quantization check, replay the project update on the saved bytes.

**Primary endpoint.** Fraction of 1,485 front vertices of the nearest fixed
pouch within 12.5 mm of any retained center, under at least 50% projected
blockage by the nearer carried pouch in the chest view. Report <10% and
10–<50% separately. Unmatched projections enter the all-update row only.
Average updates within visit, then visits equally. Compare temporal minus
each comparator, resampling paired visits 10,000 times with seed 20261216.
Report descriptive percentile intervals, win/tie/loss counts and all methods.

**Checks.** Within the fixed three-pouch bounds padded by two cells, report
the count of centers farther than 12.5 mm from every stock mesh and the
share near any mesh. Other objects also occupy the region. Compute a
stock-surface F1 from this share and recall of all three meshes' vertices
within 12.5 mm, with zero F1 for an empty map. Report exact expected front
coverage after sampling each map down to the smallest of the four counts
per frame without replacement. A zero budget gives zero coverage to all.
Repeat front coverage at 6.25 mm. Preserve the earlier single-update and
temporal counts as independent consistency checks.

**Pictures.** Per blockage group choose the frame minimizing summed absolute
deviations from the four visit-weighted coverage means. Resolve ties by
attempt and time. Also retain the frame with the largest temporal deficit to
either primary external rule under heavy blockage. Show the same chest
image and corresponding supported front vertices. The reference mesh is
only for scoring and visualization. These outcomes concern static geometry,
not hand localization, stop rates, updated RGB pixels or safety.
