# Handoff — OpenArm 環境遷移與控制驗收

提交與差異以 `git log`、`git show`、`git diff` 為準。

## Active Work

### December 13 — archive the old lab environment and migrate to the new NUC

- [x] ~~Publish the old lab `openarm-dev` once and restore it separately on `tidybot_openarm_new`.~~ [Release](https://github.com/Laiting20021202/social-safety-decision/releases/tag/openarm-dev-lab-20261213) asset digests match the [lock](hardware/openarm_dev/snapshot.lock.json). [Validation](hardware/openarm_dev/evidence/validation.json) records 146,584 file hashes and 15,137 symlink targets with zero mismatches, plus the isolated ROS/native-driver/RealSense smoke pass. The running `openarm-dev-lab-20261213` has no network/devices/privileged access and only sleeps; the original new-host `openarm-dev` remains stopped. Image/container identities are in [Docker evidence](hardware/openarm_dev/evidence/new-docker.json).
- [x] ~~Verify the selected two cameras and the requested automatic exposure/white-balance behavior.~~ The operator confirmed **chest = D435 SDK `243522070379`**, **arm = D415 SDK `327322062928`**; [roles](hardware/openarm_dev/camera-roles.json) and [final acquisition](hardware/openarm_dev/evidence/new-cameras.json) bind the views to devices. The final probe compiled in the restored environment; both explicit serials passed five-second warmup and ten advancing RGB-D pairs, RGB8/stride 1,920 with auto exposure/WB enabled. Sequential acquisition does not qualify synchronization or new calibration. USB descriptor/firmware-update IDs differ from SDK serials and are not ROS serial filters.
- The chest [warmup repeat](hardware/openarm_dev/evidence/new-chest-settled.json) visibly reduced the tint without an option setter. The user chose the auto-control test, which is complete; absolute color calibration was intentionally not performed. Images stay private. Keep explicit repeated `--serial` SDK IDs when extra cameras return; `--output DIR` is optional. [CLI checks](hardware/openarm_dev/evidence/validation.json) passed: missing/bare serial exits 2 before SDK context, help exits 0, and an absent requested serial exits 1 without opening another stream.
- [x] ~~Complete the authorized PCAN status-only exchange.~~ [CAN evidence](hardware/openarm_dev/evidence/new-can-status-query.json) records an initial 0/16 response attempt when the operator later confirmed power was off. After restored power and confirmed support/clearance, the operator authorized one down/up per `can1`/`can2` preserving FD 1M/5M and eight status refreshes per bus. All 16 IDs `0x11`–`0x18` replied in disabled state `0`; each bus recorded TX +8 / RX +8, zero bus errors and `ERROR-ACTIVE`. `can0` was untouched; no enable/disable, motion, control or parameter-write commands were sent.
- Final passive receiver tables are visible/empty, and idle disabled-drive silence is expected. Kernel logs remain permission-denied. Motor health, motion readiness and physical left/right PCAN wiring are unverified; do not infer them from successful status replies. Any future active test needs current authorization and on-site conditions.
- The delivery branch is `codex/build-openarm-dev-migration` in `/home/david/.local/state/openarm-dev-migration-20261213`. The existing [PR #35](https://github.com/Laiting20021202/social-safety-decision/pull/35) carries this work; check its current head and CI before integration. Nine archive/restore tests and the bounded refresh helper test passed; [rerun commands](hardware/openarm_dev/README.md#verification-and-recovery) are recorded. The restore-verified checkpoint is `/home/david/.local/state/openarm-recovery/20261213-openarm-dev-migration/delivery-checkpoint` (883 files, index and HEAD); the workstation checkpoint preserves the mixed source tree and records its nested-repository exclusions.
- Preserve both original environments: their comparison found 563 differing common package versions and 24 changed common source/config files. Capture v4 did not pause/restart the source; the database/workspace stability checks passed. Private attempts stay under the old NUC's `/home/hrclab/laiting/environment-backups/`; interrupted attempts must not be published. Keep credential exclusions and exact SHA exceptions for two Ubuntu public test-key fixtures. The [environment handbook](hardware/openarm_dev/README.md) owns archive scope and recovery details.
- Integration status is authoritative in [PR #35](https://github.com/Laiting20021202/social-safety-decision/pull/35). If it is open, the primary agent reviews the current diff, runs staged delivery checks and verifies current-head CI/merge conditions before integration. If it is merged, this environment delivery requires no further hardware work. Existing launcher host/container defaults, new-robot calibration, CAN side mapping and arm actuation are intentionally outside this delivery.

### December 9 — fixed-workcell research delivery

12 月 9 日的固定工位單包取放已整理為軟體測試交付。先看[單包系統手冊與實機紀錄](hardware/retail_grasp/README.md#grasp-test-固定工位單包夾取)和 [PR #27](https://github.com/Laiting20021202/social-safety-decision/pull/27)。本次的驗收證據為離線回放、關節與影像紀錄、RViz 顯示及 ROS 2 隔離測試。新版完整取放、暫停後續走與停距待實機驗收。

- [ ] 雙鏡幾何進控制 — 新增共同曝光、兩鏡 K／FK 位姿與影像 hash 的輸入；以官方 MASt3R 描述子互配與已知基線三角測量產生公制點，未匹配區不得標為淨空。先離線 replay 自體／持袋／外來物，再接 MoveIt。
- [ ] 三包真正閉環 — 讓同一 Isaac 場景消費 HOLD／已驗 reroute／恢復，移除放置控制對當前 PhysX 袋姿的依賴，左手保持可用觀察位。驗收含無障礙、固定障礙與活動人手，三包獨立物理計分、零非預期接觸、恢復後完成並錄影。
- [ ] 三包閉環實機測試入口 — 先驗收同一模擬控制介面的三包全程，再準備實機入口及未驗標定清單。實機動作依專案規則取得當輪授權。
- [x] ~~新版抬腕三包單設定驗收~~ — `24-1x-LKYTfjPe` 三包獨立 PhysX 計分通過，九次階段檢查皆保留初始抬腕位，沒有觸發重選。仍為 Temporal MONITOR，詳見[模擬入口與證據](hardware/retail_grasp/sim3d/README.md)。
- [ ] 物件融合配對驗證 — 依[研究紀錄](research/object_scene_fusion/README.md)比較 Temporal 原版、單張 mask、影片 ID 及外來人手 veto。驗收需同曝光／時戳、遮擋反例與獨立標註，再考慮接入控制。
- [x] ~~固定真人影像比較與裁切搜尋回歸~~ — [三個 profile](results/object_scene_fusion/real-hand-search-probe.json)共 63 次離線推論，任一手為 7／12、10／12、10／12，新增完整搜尋找回 813 的右下接觸手框，406 兩接觸手保留。10 項 sim3d 測試通過，340／380 仍漏、兩張胸鏡盲區無偵測，未驗完整手部召回或控制。

### Research follow-up — 三包障礙閉環

以最新 `origin/main` 建立隔離 checkout，依[雙鏡模擬手冊](hardware/retail_grasp/sim3d/README.md)的固定版本取得站點資料。先用相同曝光重播 run10 的持袋碰撞，驗證包絡涵蓋袋體及量測不確定度，再測試障礙暫停、可行改道及撤出後續走。驗收包含三包各自的物理計分、零非預期接觸，以及三種場景的感知時效。原工作樹及暫存區仍有使用者工作。

### 2026-12-07 Temporal decoder reconnection evidence

- Evidence root E is `~/.local/state/openarm-readiness/dual-control-20261207`. Its `checkpoint-before.json` records the independent restore on Thor. The source recording and site assets stay private.
- User explicitly requested the learned Temporal decoder back. `temporal_pair.py` runs real **RGB** `mast3r_joint_rgb.pt` SHA `5cd7d82fd3ae0bc7058c99d88e7f47119803eee22cf3b75305e87ad1f01f5670` on Thor, both JPEG/K/T/q16, current extrinsics, geometry + learned memories. Does NOT substitute the RGB-D-trained thin/chest.pt. `OPENARM_TEMPORAL_RGB_HEAD` defaults to the original site root checkpoint.
- `dual_bridge` concurrently runs StereoPair, SemanticPair and TemporalPair. Head geometry/classes/probability/evidence/K/T saved in `sample-NNN-temporal.npz`; JSON binds images/calibration/joints, head/runtime hashes and sequence/reset. `temporal_fusion` positive 12.5mm voxels containing current foreign metric centres expand their collision envelope (union, no new box count); all measured geometry remains. Unsupported inference stays unknown. Boxes enter scene.boxes_mm→evaluate, but strict unknown gate still HOLDs: this is not closed-loop qualification.
- E/temporal-pair-worker-smoke: 11 tests and true Thor120/121 success (1289/317ms), repeated stamp rejected; private CPU true_shape patch hashes recorded and six arrays exactly match original runtime for these two samples. Latest full sim3d suite 158 passed; single 35 passed.
- E/temporal-rgb-head-replay:20 true forwards,10 sparse saved samples120–129 recurrent/cold,37 SHA verified before GT. Both geometry+learned memories reset, not a decoder-only ablation. Recurrent visible-free-ray ghost1404 vs1766 (-20.5%) but still22.45% of evaluable front occupancy wrong, ghosts persist across10, boundary P90 70–121mm. No human class. Sample gaps1.06–2s, not full camera video. Agent observer_hold owns private evaluation only.
- SAM3 uses hand/arm/person shared embedding; actual image-level12/12 positive,7/7 negative, no pixel recall claim. Both-camera geometry/semantic hashes and FK exposure alignment checked. E/two-view-negative-control: actual paired MASt3R737 matches, blank chest0, blank wrist0.
- Ownership: both-camera FK shadow→unknown,6mm held-filter margin, released RGB pouches explicit known-world collision objects; human always overrides. New provisional detach preserves last held RGB/FK provenance as released_fk_prior until successful released RGB pose. No source means unknown; prior cannot pass row inspection. See known_objects schema and E/provisional-detach.
- E/new-ownership-replay156 samples: sample128 live56→0 but33 retained boxes; release gap141 temporarily foreign before fit. Strict gate not relaxed. Recoloring gray history is NOT clearing occupancy.
- Isaac run4 `/run/user/1004/openarm-dual/24-1x-smUteMaU` and run5 `24-1x-ln8yOERk`:3/3 PhysX PASS at1x, RGB/PnP supported release, MONITOR only. Run5 1201 pairs/190 probes, final live0/retained38/known3. Run5 predates provisional detach + restored head.
- Run6 `24-1x-Dh147goI` finished FAIL on bag 1 before releasing. RGB backing gaps 19.48→9.39→4.50 mm; release limit 3 mm. Real Temporal: 48 probes / 35 successes / 28 memory reuses, zero expanded boxes.
- Run7 `24-1x-cSbFnuUm` finished FAIL on bag 1 before release. Two fixed-scene planners now use the pinned six-fixture manifest, and the observer worker receives measured RGB-held geometry and released object IDs. The backing correction saw 5.64 mm. Its MoveIt call compared the commanded 2.5 mm finger joint against the measured 18.09 mm. E/run7-finger-replay/report.json replays the same exposure/profile using the actual measured finger and exposes an independent right_link7/carried_pouch collision. 52 probes / 42 head successes / 34 memory reuses / zero expanded boxes. Holds: 31 insufficient route coverage, 11 reciprocal matches, 10 invalid metric scale. All 52 exceeded the 450 ms decision age limit (p50 1,250.735 ms, p90 1,873.857 ms).
- E/plan-fcl-support/dimensions-diagnostic: same run6 pose/profile/ACM, 40×150×200 mm collides at 11/11 states, and test sizes 20×124×174 / 16×118×168 mm pass 11/11. This does not qualify smaller envelopes for a bent, imperfectly localized pouch. The current box remains in service.
- Runs 8 and 9 stopped during wrist reacquisition because the observation entered the right-arm correction checks. `observe_backing` now checks the stationary right arm separately, and actual `repair_backing` uses the exposure-measured finger position and the current grip drive target.
- Run10 `24-1x-bmTNivOa`, E/isaac-dual-10.log: the corrected request reached FCL. First-pouch estimated backing gap 6.34 mm, 1 mm correction rejected on right_link7/carried_pouch, zero steps executed and no release. 48 probes, 36 successful heads and 30 memory reuses, no expanded groups. All held (29 unobserved routes, 7 insufficient reciprocal matches, 12 invalid metric scale), all exceeded 450 ms (p50 1,277.8 ms). The 20×124×174 mm test box missed true seven-band vertices by up to 16.02 mm in 7/13 exposures; original 40×150×200 mm also missed up to 6.02 mm in 2/13. Sim collision dimensions unchanged.
- Reproduction: OPENARM_SIM_SITE=/home/david/Desktop/laiting/碩論 ACCEPT_EULA=Y SIM_OUTPUT_ROOT=/run/user/1004/openarm-dual SIM_RVIZ=0 ./hardware/retail_grasp/sim3d/run.sh 1 24 dual-audit. E/score-payload-envelope.py compares audit-only same-tick shell geometry offline with the controller RGB/FK attachment.
- RViz input panels show receipt-checked actual chest/wrist JPEGs and head memory state. image_msg argument crash fixed via direct Image. Run5 replay evidence is indexed under E/rviz-run5-replay.mp4.
- Storage root~1GB, tmpfs~620MB before run6. Finished runs1–5 independently SHA archived on Thor E-equivalent isaac-archive; E/isaac-archive-manifest*.json. Local sample NPZ losslessly compressed; original byte SHA refers to Thor copy. Stock now writes compressed samples directly. Archive before any deletion.
- DA3 and SGBM held-out free-space candidates failed (E/dense-heldout,E/sgbm-heldout); no GT tuned correction. Scout allows explicit separate Isaac-only observed-occupancy/unknown-assumed-free comparison, but none implemented. Do not silently weaken strict/hardware gate.

Remaining research includes the deformed pouch envelope, ghost occupancy, route coverage and exposure-to-decision latency. Three-bag obstacle control, 3–4× end-to-end speed and sim-to-real qualification remain open. Keep the acceptance evidence with the next research delivery.

### Hand-only Isaac branch

- User limits dynamic triggers to hands and accepts the stronger segmentation component. SAM3 hand and pouch prompts share an image encoding; same exposure identities bind the masks to the Temporal pointmaps. Generic point changes and payload points do not enter the hand obstacle set.
- The experimental `hand-route` single-pouch mode uses two calibrated RGB views (the side camera is fixed in this trial), a conservative cross-view hand hull, reciprocal velocity association and an arm/pouch sweep over the next 0.48 simulated seconds. Unsupported hands retain a silhouette check. A held route needs three successive clear observations to resume. A metric-only detour uses scoped MoveIt fixture planning and timed rechecking.
- E=`/home/david/.local/state/openarm-readiness/hand-route-20261207`. First reach `83911-3x-amqCKDnu` passes 1/1 and records zero hand or arm contacts, 40 holds / 65 proceed, one resume, no accepted detour, max 1 concurrent metric hand for the 2 animated hands. E/hand-reach-hold-resume.mp4 and .json. The observed input age is not wall-clock real-time control because Isaac pauses waiting for each response.
- `hand-capture` produced 80 paired RGB exposures with audit-only instance IDs and depth. E/student72/report.json holds comparison against SAM3 on two held-out scaffold episodes. SAM3 selected on lower false positives. E/pouch-surface-audit.json: 9 accepted almost-unoccluded observations, YZ visible surface midpoint comparison, median 13.17→1.07 mm, no full-pose or real-world claim.
- The compact run `83911-3x-4SZnG5c7` passed 1/1 with 40 holds, 65 proceeds and no hand contact. MoveIt rejected one detour on goal collision; sample 46 resumed automatically. Two RGB-derived position changes (4.02 and 4.35 mm) reached the native placement computation. Warm processing median was 642.3 ms. E/hand-route-final-evidence.json and hand-route-final.mp4 show the result. Pouch SAM3 can be empty, so the known print can provide a bounded PnP estimate in the same exposure. Simulator source archive, camera pose and test results are in E. Physical tests remain paused.

## Decisions

| Decision | Default taken | To reverse |
|---|---|---|
| 研究輸入 | t0 一次深度，後續 RGB、標定與同步 FK。[接續計畫](research/rgb_only_restock/README.md)、[相機設計](research/camera_extrinsics/README.md)與[文獻](參考資料/README.md)保留 | 使用者變更輸入條件時另列比較組 |
| 抬腕觀察 | 保留選中視角，在 approach／carry／return_wrist 前用獨立 fixture-only MoveIt 驗完整右臂樣本與左臂連接 | 配對試驗支持其他觀察策略後更新 |
| 三包控制 | dual-audit 使用 RGB/PnP/FK 放置；Temporal 為 MONITOR，障礙閉環仍未驗收 | 完成閉環對照與獨立驗收後另批接線 |
| 物件所有權 | 追蹤 ID、共同移動、當幀遮罩及外來人手證據分開，重疊未知時另找腕鏡視角 | 有實際遮擋標註與完整反例測試才調整 |
| 手框搜尋 | 模擬 bridge 的 --hand 掃整張及原有三個裁切區，保留跨裁切重疊框聯集，其他呼叫者預設維持舊行為 | 有配對召回與延遲證據才更改，框數不當手數 |

## Deviations from the plan

啟發式持袋遮罩未過負例，已移出預設程式。官方 EdgeTAM 固定 ID 在四幀合成遮擋試驗吞入 96.57% 人手像素。同曝光離線融合雖把 706 個前景點降為 43 個，仍留一個盒。精選結果與反例見[研究紀錄](research/object_scene_fusion/README.md)。

已補真人介入正例，無像素真值或控制驗證。[雙目探測](results/object_scene_fusion/stereo-probe.json)在兩個 Isaac 曝光中，用已知基線把已放袋面的誤差中位數從 33.62 降至 20.51 mm，全圖尾端誤差仍大，沒有部署到控制。

## Intentionally not done

The December 13 environment delivery does not retarget experiment launchers, map PCAN channels to physical arms, validate new-robot calibration, enable/move motors or perform absolute color calibration. Its status-only exchange is not motion acceptance.

尚未整合自動語意、物件關係或完整三維速度，沒有共同 backbone 或聯合訓練。本批沒有實體動作或 sim2real 驗收。原始資料與模型維持私有，舊備份遷移收據留在 `~/.local/state/openarm-recovery/`，不把清理或搬動資料當成下一步預設動作。
