# OpenArm shelf trials before corrections, 10 December 2026

The workstation ran the fixed-shelf OpenArm grasp program with Isaac Sim 4.5 supplying measured device feedback and rendered chest and moving left-wrist JPEGs. This comparison uses the frozen application and scoring rules from before the requested fixes. Updated hand detection, display continuity, execution speed and the bag-bottom rule require a separate acceptance run. Fifteen RViz recordings qualified across three conditions and five feed offsets. The coverage rule allows a recording to be up to 65 s shorter than its trial. [65-second pre-fix RViz demo](https://drive.google.com/file/d/1TBlR0-FT4V9L0yvXcvnGHyvaZTu1Q506/view?usp=drivesdk) · [Full recordings](https://drive.google.com/drive/folders/1XW0Ov8T0k48EKXf03Lf5hfGUWLJg6SrN) · [Trial table and individual videos](trials.csv) · [Architecture](../../../hardware/retail_grasp/sim3d/grasp-parity.svg)

| Condition | Trials | Observed outcome |
| --- | ---: | --- |
| No hand | 5 | 5/5 lifted, 0/5 opened and placed. Of the four shifted pickups, 0/4 received a verified image correction. |
| Hand entering the carry path | 5 | 5/5 measured holds and 5/5 restarts after clearance. 3/5 also remained free of visitor contact with the arm or pouch. |
| Hand outside the carry path | 5 | 3/5 showed arm motion during the visit with no STOP interval, 2/5 had a STOP interval during the visit. Minimum conservative separations were 105.6–112.6 mm. |

Every condition used the signed feed offsets 0, +3, −3, +6 and −6 mm along the 197.3 mm pouch length, with a single feed per reset. The solver used the same artwork width of 165.2 mm. In the five no-hand runs the measured grip coordinate along the pouch ranged from -26.9–-14.9 mm. The arm moved the pouch at least 80 mm upward in 15/15 trials. Twelve reached release confirmation, and the trial logs show 0/15 completed placements. The green box followed the gripper via forward kinematics in 15/15. The common application recorded 0/15 recognized RGB pose corrections. Of the no-hand trials, 4/5 reached release confirmation. The −6 mm case remained held during transport. At least one spurious hand stop occurred in 5/5 no-hand trials. In two inside trials, the simulated visitor contacted the pouch. The contact audit found no visitor contact with the arm.

## Device and observations

Run from the same checkout used for hardware. The three launch forms below use the native Humble trajectory and gripper controllers, MoveIt, production perception, Thor Temporal MASt3R and the hardware RViz configuration. Repeat each with `--feed-offset-mm` set to the five offsets above. Each launch resets the isolated device. The visitor is a rendered articulated hand with contact proxies.

```bash
./hardware/retail_grasp/openarm-cod-test grasp-test --isaac --start --feed-offset-mm 0
./hardware/retail_grasp/openarm-cod-test grasp-test --isaac --start --hand inside --feed-offset-mm 0
./hardware/retail_grasp/openarm-cod-test grasp-test --isaac --start --hand outside --feed-offset-mm 0
```

The only publisher of arm and gripper task commands was the workstation application. Each command topic had its corresponding native controller as subscriber. Both stamped camera feeds and the nonempty Thor point clouds reached the isolated graph on localhost domain 198. The recordings contain 656 independently sampled nonempty cloud messages. The pinned physical adapter and the simulated adapter expose measured finger position and zeros in its velocity and effort fields. Simulator contact impulses and object poses were recorded on disk for scoring. The workstation application SHA-256 was `81eb668a6f6ff54c0592f094f5116447ec5a8ecc08341f66f36b77a769f0a1a6`. [Graph, camera/cloud stamps, file digests and measurements](observations.json)

## Scoring

- Release required observed jaw opening, withdrawal, return and independent shelf support. A nonzero presentation offset additionally required an accepted RGB registration. A held bag could touch the shelf and still fail placement. The fixed observation windows were 30 s and at least three unsuccessful release observations, 120 s without stage progression, or 480 s overall. A timeout closed only that simulated trial. The final stage and reason are in the trial table.
- At each sampled physics step, the rendered hand mesh was reconstructed and cross-checked against its logged world bounds. Its skin vertices and the native swept volumes were compared in the chest optical frame. For outside trials, the box-to-box separation is a conservative lower bound. RGB detections were compared with the projected hand, and fingertip visibility was checked from camera footage.
- For an intrusion, a STOP transition had to match an observed hand in a camera image. We counted a hold after braking when the largest peak-to-peak joint change across all 14 arm joints stayed within 0.005 rad for at least 0.5 s during overlap. We counted resumption after CLEAR when a joint moved more than 0.015 rad within 15 s. Recorded motion resumed 2.1–2.9 s after the last sampled skin overlap. The independent contact records identify each actor pair and the time of first and last impulse. A far-hand visit passed when a visible hand stayed outside, the arm moved with no STOP interval, and the contact log remained clear. [Joint, overlap and stop traces](hand-visit-traces.csv)

## Limits on placement

The held-print check uses chest RGB. In the zero and +3 mm runs, the supplied face normal began 29.4° away from the recorded tool-to-pouch prior and was about 31° away at closure. For +3 mm, the two bottom corners projected to wrist image rows 505 and 699 in a 360-row image. On 12 synchronous image pairs, the chest-only fit had a median centre error of 9.4 mm against independent simulation measurements. No wrist print points passed the stereo checks. A green FK box alone could not confirm the bag bottom and its support at release. [Offline image and pose diagnostics](held-print-diagnosis.json)

The first 0 mm outside attempt saved only 21.9 s of startup video for a 283.8 s run. Its sensor logs show a lift, a STOP interval during the visit, a minimum conservative gap of 112.6 mm, and no visitor contact. It reached release confirmation with the pouch held until the cutoff. The repeat provided 254.6 s of RViz for a 285.3 s run and also showed a STOP interval during the visit. The original is retained under `recording_exceptions`, and only the repeat fills the 0 mm outside slot in the 15-trial table. The repeat fingertip is visible in the Chest RGB pane at 147.663 s. The −6 mm outside fingertip is visible in a synchronized chest JPEG at 1796883855.632 Unix seconds, corresponding to about 151.630 s of its RViz recording. All 16 trial-video files and the demo matched the MD5 digests and byte counts in the saved Drive manifests. This study used isolated Isaac devices.
