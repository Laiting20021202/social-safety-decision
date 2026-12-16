# Two-hand line-of-sight test · 16 December 2026

This is a diagnostic extension of the 80 recorded visits, with new Isaac trials.
It is exploratory. The first pilot exposed a grasp loss before occlusion.
One capture ended during X11 window discovery and another held before the reach.
The latter two had no visitor event. Retain all three in the attempt log.
The following comparisons were specified after setup, before the first usable
panel sequence was scored. They do not replace the original 80 visits.

* In the main conditions two separate shoppers approach from opposite sides.
  The primary hand follows the inside script, the second the outside script.
  Hide both meshes until the same measured trigger (100 mm along base x).
  Approach speed 2×, arm transit 1.5×. A 120 × 430 × 4 mm opaque display card
  moves through the camera sight lines only. Delayed onset, early onset, offset
  partial mask and card absent are distinct schedules. Narrow and single-hand
  scenes, if run, are extra diagnostics. Keep safety and physics enabled.
* Audit each hand separately using the rendered depth and geometry, never the
  commanded card time alone. For strict bilateral camera occlusion require ≥10
  projected hand vertices per view, ≥95% with the nearer panel depth (±6 mm),
  zero visible hand pixels (±12 mm). Require both hands on the same exposure for
  the joint event. Distinguish one blocked view with ≥3 visible pixels in the
  other, partial blockage, unobserved and indeterminate cases. Inspect the
  source RGBs. Report whether the given hand was detected before occlusion.
* Compare the parent study's four frozen memory settings at all aligned updates.
  Report hands separately from fixed shelf geometry. Use logged detector
  updates, retain empty proposals, assign 3-D boxes one-to-one to hands by
  optimal total box IoU and score missing hands zero. Primary hand localization
  endpoint is IoU ≥0.25 with each current ground-truth hand's axis-aligned
  bounds. Also report mesh IoU and unmatched boxes. A short (450 ms, observation
  time) last-nonempty-box carry is a separate exploratory illustration, offline
  only. It is neither model memory nor an acceptable fresh safety observation.
* Compare the E output to the saved F route, with feedback corroborating route
  progress. Show unknowns, missing detections and late packets separately. An
  offline intersection never establishes a different physical stop or safety
  rate. Report actual stop command, velocity settling and PhysX contact in the
  live memory-on run. Check event order relative to the occlusion.
* Measure fixed-pouch front coverage at 12.5 mm and matched support counts as in
  the parent study. Define the comparison window by at least 10 depth-verified
  panel-blocked hand vertices in one view. Include off-surface support and
  semantic voxel IoU. Separate the static scene from moving-hand results.
  These are repeated observations within a few trajectories. Report counts and
  paired differences descriptively, without independent-frame significance tests.
