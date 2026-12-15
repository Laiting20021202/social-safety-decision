"""NUC-side supplemental veto. No ROS, CAN, trajectory or release authority."""

import json
import math
import os
import re
import sys
import time
from pathlib import Path

LIFT_LINKS = frozenset(f"openarm_right_link{i}" for i in range(1, 8))
FRESH_NS = 450_000_000
MAX_GAP_NS = 1_000_000_000
SERIALS = ["319522065801", "241222061342"]


class HandStop(RuntimeError):
    pass


class LiftHold(HandStop):
    """The sole left-arm publication was vetoed before reaching the controller."""


def state_path(run):
    if not re.fullmatch(r"/tmp/openarm-hand-rgb-[A-Za-z0-9]{8}", run):
        raise HandStop("Invalid hand-stop session")
    return Path(run) / "hand-state.json"


def validate(row, run, now, *, max_age=FRESH_NS):
    if not isinstance(row, dict) or row.get("run") != run:
        raise HandStop("Wrong hand-stop session")
    if row.get("veto") is not False:
        raise HandStop(f"Hand veto latched: {row.get('veto')}")
    stamps = row.get("stamps")
    if (
        row.get("serials") != SERIALS
        or not isinstance(stamps, list)
        or len(stamps) != 2
        or any(type(s) is not int for s in stamps)
    ):
        raise HandStop("Missing RGB pair or wrong camera identities")
    skew = max(stamps) - min(stamps)
    if skew > 45_000_000 or not all(0 < s <= now for s in stamps) or (
        max_age is not None and now - min(stamps) > max_age
    ):
        raise HandStop(
            f"Invalid current RGB pair: age_ms={(now - min(stamps)) / 1e6:.1f} skew_ms={skew / 1e6:.1f}"
        )
    return stamps


def rectangles(row):
    boxes = row.get("hands", [])
    if not isinstance(boxes, list) or len(boxes) > 64:
        raise HandStop("Ambiguous hand regions")
    for box in boxes:
        if (
            not isinstance(box, list)
            or len(box) != 4
            or any(type(x) is not int for x in box)
        ):
            raise HandStop("Invalid hand rectangle")
        x, y, w, h = box
        if x < 0 or y < 0 or w <= 0 or h <= 0 or x + w > 320 or y + h > 180:
            raise HandStop("Hand outside camera bounds")
    return boxes


def wrist_regions(row):
    regions = row.get("wrist", [])
    if not isinstance(regions, list) or len(regions) > 32:
        raise HandStop("Invalid wrist evidence")
    for item in regions:
        if not isinstance(item, list) or len(item) not in (3, 4):
            raise HandStop("Invalid wrist hand")
        stamp, sample, boxes = item[:3]
        if (
            type(stamp) is not int
            or not isinstance(sample, list)
            or len(sample) != 2
            or type(sample[0]) is not int
            or abs(stamp - sample[0]) > 25_000_000
            or not isinstance(sample[1], list)
            or len(sample[1]) != 16
            or not all(type(x) in (float, int) and math.isfinite(x) for x in sample[1])
            or not rectangles({"hands": boxes})
            or len(item) == 4 and (not isinstance(item[3], list) or len(item[3]) != len(boxes))
        ):
            raise HandStop("Invalid wrist pose or rectangle")
    return regions


class Guard:
    def __init__(self, run, *, any_hand=False, read_pair=None):
        self.any_hand = any_hand
        self.stop_only = False
        self.auto_resume = False
        self.grasp_test = False
        self.feeding = False
        self.independent = False
        self.hand_status = None
        self.status_sample = None
        self.hand_stopped = False
        self.in_transit = self.gap_hold = self.stale = False
        self.gaps = 0
        self.stationary_left = None
        self.lift_endpoint = None
        self.exposure = 0
        self.run = run
        self.path = state_path(run) if read_pair is None else None
        self.read_pair = read_pair
        self.failed = None
        self.last = [0, 0]
        self.route = None
        self.pose = None
        self.checked = None
        self.observing = False
        self.waiting_return = self.return_hit = False
        self.polling_transit = False
        self.paused = False
        self.observer_pause = None
        self.observer_still = False
        self.stopped_pose = None
        self.require_3d = False
        self.voxel_gate = False
        self.voxel_only_stop = False
        self.voxel_report = None
        self.last_voxel_event = None
        self.voxel_decision = None
        self.stop_reason = None
        self.voxel_hit = False
        self.voxel_seen = False
        self.hand_metric = None
        self.hand_voxels = None
        self.voxel_source = None
        self.revalidating_hand_clear = False
        self.last_3d = (0, 0)
        self.present = False
        self.conflict = False
        self.sam_stamp = 0
        self.evidence = ((), ())
        self.shapes = None
        self.stable_since = None
        self.stable_hand = None

    def track_conflict(self, packet, hands, times):
        # Repeated polls of one stereo pair cannot establish persistence.
        if (packet.get("source") != "stereo_landmarks" or any(packet["unresolved"])
                or not self.conflict or not self.paused or self.observer_pause is not None
                or len(hands) != 1 or hands[0]["velocity"] is None
                or math.hypot(*hands[0]["velocity"]) > .05):
            self.stable_since = self.stable_hand = None
            return
        center = hands[0]["box"].mean(0)
        if (self.stable_since is None or times[0] - self.last_3d[0] > 350_000_000
                or math.dist(center, self.stable_center) > .02):
            self.stable_since, self.stable_center = times[0], center
        self.stable_hand = hands[0]

    def detour_ready(self):
        return (self.require_3d and self.paused and self.conflict and self.observer_still
                and self.observer_pause is None and self.stable_since is not None
                and self.last_3d[0] - self.stable_since >= 450_000_000
                and 0 <= time.time_ns() - min(self.last_3d) <= FRESH_NS)

    @property
    def workstation(self):
        return self.grasp_test and self.read_pair is not None

    @property
    def clearance_stamps(self):
        if self.voxel_only_stop and self.voxel_source is not None:
            return self.voxel_source
        return (self.last[1],) if self.independent and self.feeding and not self.voxel_gate else self.last

    def confirm_hold(self, stopped):
        """Only the stop loop may establish rest, never an image prediction."""
        if not self.paused:
            self.stopped_pose = None
            return
        if self.stopped_pose is not None:
            if (stopped and self.pose is not None and
                    all(abs(x - y) <= .005 for x, y in
                        zip(self.pose[:14], self.stopped_pose, strict=True))):
                return
            if not self.workstation:
                raise HandStop("Arm drift during stationary projection recheck")
            self.stopped_pose = None
        if stopped and self.pose is not None and len(self.pose) >= 14:
            self.stopped_pose = tuple(self.pose[:14])

    def assess(self, boxes, wrist=(), shapes=None, *, unlocated_wrist=False):
        if self.observer_pause is not None and (
            not self.observer_still or self.pose is None
            or not all(abs(a - b) <= .005 for a, b in zip(self.pose[:7], self.observer_pause, strict=True))
        ):
            raise HandStop("Observer moved during hand hold")
        if self.stationary_left is not None:
            if (not self.observer_still or self.pose is None or
                    any(abs(a - b) > .005 for a, b in zip(self.pose[:7], self.stationary_left, strict=True))):
                if not self.workstation:
                    raise HandStop("Left observer drifted during shelf stop monitoring")
                # The fixed-observer exemption expired. Project both arms again.
                self.stationary_left = self.checked = None
            if not boxes and not wrist:
                self.stationary_left = None
        self.evidence = (boxes, wrist)
        self.shapes = shapes if self.stop_only and self.auto_resume else None
        self.present = bool(boxes or wrist or unlocated_wrist)
        if not self.present:
            self.checked = None
            self.conflict = False
            return
        if self.any_hand:
            raise HandStop("Hand seen on fixed route")
        if self.observing and self.waiting_return:
            self.return_hit = True
            return
        if self.observing and not (self.stop_only and self.auto_resume):
            raise HandStop("Hand seen during left observation")
        if self.route is None or self.pose is None:
            if self.workstation:
                # Startup observations precede the first sweep. No command can use them.
                self.conflict = False
                self.checked = None
                return
            raise HandStop("Hand observed without a checked route")
        key = (self.route, getattr(self.route, "sent_time", 0), self.pose, boxes, wrist, self.shapes)
        self.conflict = False
        if self.checked == key and not unlocated_wrist:
            return
        if unlocated_wrist:
            self.interrupt("unknown wrist", "Wrist hand location unresolved", projection=True)
        for _, sample, regions, *geometry in wrist:
            if self.independent and sample is None:
                shape, view = geometry
                hit = self.route.observed_wrist_intersection(regions, self.pose, shape, view, self.feeding)
            else:
                if not (self.stop_only and self.auto_resume):
                    geometry = []
                hit = self.route.wrist_intersection(regions, self.pose, sample[1], *geometry)
            if hit is not None:
                # A single wrist projection fully inside the carried print
                # can be the artwork. Brake immediately. No motion permit
                # until rest and fresh independent clearance in both views.
                if (sample is not None and self.stop_only and self.auto_resume and self.polling_transit
                        and self.observer_still and not boxes and len(wrist) == len(regions) == 1
                        and geometry and isinstance(hit, tuple) and hit[0] == "measured"
                        and hit[1] == "carried_pouch"
                        and callable(getattr(self.route, "inside_print", None))
                        and self.route.inside_print(regions[0], sample[1], geometry[0][0]) is True):
                    self.conflict = self.paused = True
                else:
                    self.interrupt(hit, "Wrist hand enters route or view unresolved", projection=True)
        options = {"shapes": self.shapes} if self.shapes else {}
        if self.independent and self.feeding:
            options["working_hand"] = True
        overlap = self.route.hand_intersection(boxes, self.pose, **options) if boxes else None
        if overlap is not None:
            # The fixed left wrist can occupy most of the chest image. Only
            # separate it when every left command is constant, measured still
            # and on target. The sweep gives every right/payload hit priority.
            if (self.stop_only and overlap[0] == "observer" and self.route.held_observer
                    and self.observer_still and all(
                        abs(a - b) <= .005 for a, b in
                        zip(self.pose[:7], self.route.joints[0, :7], strict=True)
                    )):
                if self.stationary_left is None:
                    self.stationary_left = tuple(self.pose[:7])
            else:
                self.interrupt(overlap, f"Hand enters route: {overlap}", projection=True)
        # A pause stays in force until the independent clearance window
        # succeeds. Record a positive separation even while that timer runs.
        self.checked = None if self.conflict else key

    def visible_clear(self, sweep):
        """Proof for this pose, route progress and both current projections."""
        return (self.auto_resume and self.stop_only and self.present
                and sweep is not None and sweep is self.route and self.pose is not None
                and not self.conflict and not self.stale and not self.failed
                and self.observer_pause is None and any(self.evidence)
                and self.checked == (sweep, getattr(sweep, "sent_time", 0),
                                     self.pose, *self.evidence, self.shapes))

    def assess_voxel_hands(self, row, boxes, wrist, stamps, now):
        from active.hand_voxel_gate import metric_boxes

        self.present = bool(boxes or wrist)
        self.evidence = boxes, wrist
        self.shapes = None
        self.checked = None
        self.conflict = False
        self.hand_metric = None
        self.hand_voxels = self.voxel_source = None
        self.voxel_decision = None
        if not row.get("camera_pair_valid"):
            self.stale = self.gap_hold = True
            if self.voxel_only_stop:
                self.paused = True
            else:
                self.interrupt("unknown", "Current dual-camera observation unavailable", projection=True)
            return
        if not self.present:
            return
        self.voxel_seen = True
        packet = row.get("hand_voxels")
        self.hand_metric = metric_boxes(packet, now, stamps)
        if self.voxel_only_stop and self.hand_metric:
            from active.hand_voxel_gate import occupied_centers

            self.hand_voxels = occupied_centers(packet)
            if self.hand_voxels is None:
                self.hand_metric = None
            else:
                self.voxel_source = tuple(packet["stamps"])
        # The guard polls faster than ROS. An expired hand remains a possible
        # obstacle, never a proof of separation. Keep its original exposure.
        candidate = packet
        boxes_mm = self.hand_metric
        if not self.voxel_only_stop:
            candidate = packet or row.get("hand_veto")
            boxes_mm = self.hand_metric or metric_boxes(candidate, now, stamps, veto=True)
        checked = boxes_mm and self.route is not None and self.pose is not None
        hit = self.voxel_sweep_hit(self.route, self.pose, boxes_mm) if checked else None
        origin = tuple(candidate["stamps"]) if boxes_mm else ()
        route_id = getattr(self.route, "experiment_id", None)
        decision_ns = time.time_ns()
        if hit is not None:
            self.voxel_decision = dict(source_ns=origin, route_id=route_id, hit=hit, decision_ns=decision_ns)
            self.voxel_hit = True
            self.interrupt(hit, "Hand enters the remaining robot or pouch sweep", projection=True)
        elif not self.hand_metric and not self.voxel_only_stop:
            self.interrupt("unknown", "Hand detected; 3D localization pending", projection=True)
        elif checked:
            self.checked = (self.route, getattr(self.route, "sent_time", 0),
                            self.pose, *self.evidence, self.shapes)
        if self.voxel_report and self.route is not None:
            key = (route_id, origin, bool(self.hand_metric), bool(hit), self.conflict)
            if key != self.last_voxel_event:
                self.last_voxel_event = key
                self.voxel_report("hand_sweep", source_ns=origin, rgb_ns=stamps,
                                  age_ms=round((now-min(origin))/1e6, 1) if origin else None,
                                  boxes_mm=boxes_mm, fresh=bool(self.hand_metric),
                                  remaining=True, hit=hit, blocked=self.conflict,
                                  route_id=route_id, decision_ns=decision_ns,
                                  localization=row.get("hand_3d_state"),
                                  occupied_voxels=len(self.hand_voxels) if self.hand_voxels is not None else None)

    def voxel_sweep_hit(self, sweep, pose, boxes):
        if self.voxel_only_stop:
            return sweep.occupied_voxel_hit(boxes, self.hand_voxels, pose)
        return sweep.metric_hit(boxes, pose, remaining=True)

    def blocks_candidate(self, sweep, pose):
        if self.voxel_gate:
            if self.stale or not self.present:
                return self.stale
            if self.hand_metric:
                return self.voxel_sweep_hit(sweep, pose, self.hand_metric) is not None
            # Only clear an established Isaac hold with new separation evidence.
            return not self.voxel_only_stop or self.paused
        if self.require_3d:
            if not self.detour_ready():
                return True
            age = (time.time_ns() - min(self.last_3d)) * 1e-9
            if (sweep.stationary_intersection(self.stable_hand)
                    or sweep.temporal_intersection([self.stable_hand], pose, age) is not None):
                return True
        boxes, wrist = self.evidence
        return (
            sweep.hand_intersection(boxes, pose) is not None
            or any((sweep.observed_wrist_intersection(regions, pose, rest[0], rest[1], self.feeding)
                    if sample is None else sweep.wrist_intersection(regions, pose, sample[1])) is not None
                   for _, sample, regions, *rest in wrist)
        )

    def set_hand_stop(self, stopped):
        if self.hand_status is not None and self.hand_stopped != stopped:
            self.hand_stopped = stopped
            if not stopped:
                self.stop_reason = None
            self.hand_status(stopped)

    def interrupt(self, hit, reason, *, projection=False):
        self.conflict = True
        self.stop_reason = reason
        if self.grasp_test and projection:
            self.set_hand_stop(True)
            if self.polling_transit or self.read_pair is not None and self.route is not None:
                self.paused = True
                return
        if self.stop_only:
            endpoint = self.lift_endpoint
            if (endpoint is not None and self.auto_resume and self.route is endpoint.route
                    and not self.require_3d and not self.polling_transit):
                # After entry all projections keep the stationary hold blocked.
                # The first hit must postdate proven rest and be an arm link.
                if self.paused:
                    return
                if (endpoint.ready(self.exposure) and isinstance(hit, tuple)
                        and hit[0] == "measured" and hit[1] in LIFT_LINKS):
                    self.paused = True
                    return
            # A projection arriving *after* a confirmed stop cannot establish
            # contact depth. Keep the hold blocked. A 3D hit still latches.
            if (projection and self.auto_resume and self.polling_transit and self.paused
                    and self.stopped_pose is not None and isinstance(hit, tuple)
                    and hit[0] == "measured"):
                self.confirm_hold(True)
                return
            # A valid wrist box without a mount must also clear before rejoining.
            # Invalid evidence, present contact and non-transit hits still latch.
            if (self.auto_resume and self.polling_transit and
                    (hit == "unknown wrist" or isinstance(hit, tuple) and hit[0] == "planned")):
                self.paused = True
                return
            raise HandStop(reason)
        # The observer cone can contain the optical origin. Keep it stopped,
        # require disappearance in both views and reject any observer drift.
        if (self.polling_transit and isinstance(hit, tuple) and hit[0] == "observer"
                and self.route.held_observer is True and self.observer_still):
            if self.observer_pause is None:
                self.observer_pause = tuple(self.pose[:7])
            self.paused = True
            return
        # Current working-arm overlap, missing projection and races latch.
        if self.polling_transit and isinstance(hit, tuple) and hit[0] == "planned":
            self.paused = True
            return
        raise HandStop(reason)

    def check(self):
        if self.failed:
            raise HandStop(self.failed)
        try:
            row = self.read_pair() if self.read_pair is not None else json.loads(self.path.read_bytes())
            now = time.time_ns()
            recover = self.auto_resume and (
                self.in_transit or (self.observing and self.stop_only and self.polling_transit)
            )
            # A delayed pair can only request a hold. The original age
            # limit remains mandatory for every arm and gripper publication.
            workstation_hold = self.workstation and (recover or self.route is not None)
            if self.grasp_test:
                recover = workstation_hold
            max_age = None if workstation_hold else MAX_GAP_NS if recover else FRESH_NS
            self.independent = self.workstation and row.get("independent") is True
            if self.independent:
                stamps = row.get("stamps")
                if (row.get("run") != self.run or row.get("veto") is not False or row.get("serials") != SERIALS
                        or not isinstance(stamps, list) or len(stamps) != 2
                        or any(type(t) is not int or not 0 <= t <= now for t in stamps) or not stamps[1]):
                    raise HandStop("Invalid local camera identities or exposures")
                wrist_only = self.feeding and not self.voxel_gate
                required = stamps[1:] if wrist_only else stamps
                skewed = not wrist_only and max(stamps) - min(stamps) > 45_000_000
            else:
                stamps = validate(row, self.run, now, max_age=max_age)
                required, skewed = stamps, False
            gaps = row.get("gaps", 0)
            if type(gaps) is not int or gaps < self.gaps:
                raise HandStop("Invalid hand gap counter")
            self.stale = skewed or now - min(required) > FRESH_NS
            if self.stale or gaps != self.gaps:
                if not recover:
                    raise HandStop("Hand update gap outside transit")
                self.gaps = gaps
                self.gap_hold = self.paused = True
            if row.get("any_hand", False) is not self.any_hand:
                raise HandStop("Hand policy mismatch")
            if (any(a < b for a, b in zip(stamps, self.last)) or
                    not self.independent and stamps != self.last and any(a == b for a, b in zip(stamps, self.last))):
                raise HandStop("Reordered RGB evidence")
            self.exposure = row.get("first_hand_ns", 0)
            if type(self.exposure) is not int or not 0 <= self.exposure <= min(stamps):
                raise HandStop("Invalid hand evidence time")
            unlocated_wrist = self.read_pair is not None and row.get("unlocated_wrist") is True
            boxes, wrist = rectangles(row), wrist_regions(row)
            shapes = row.get("hand_shapes")
            if self.independent:
                regions = rectangles({"hands": row["wrist_boxes"]})
                if regions:
                    wrist = [(stamps[1], None, regions, row["wrist_shapes"], row.get("wrist_view"))]
                if self.feeding and not self.voxel_gate and now - stamps[0] > FRESH_NS:
                    boxes, shapes = [], []
            if not (workstation_hold and self.stale):
                self.status_sample = row
                if self.voxel_gate:
                    self.assess_voxel_hands(row, boxes, wrist, stamps, now)
                    # A separated voxel box does not override the independent
                    # image projections or an unregistered wrist observation.
                    if not self.voxel_only_stop and not self.conflict and not self.stale:
                        # A metric separation is not a cached projection check,
                        # including when no per-hand shape was supplied.
                        self.checked = None
                        self.assess(boxes, wrist, shapes, unlocated_wrist=unlocated_wrist)
                else:
                    self.assess(boxes, wrist, shapes, unlocated_wrist=unlocated_wrist)
            if self.require_3d:
                from active.hand_forecast import verified
                packet = row.get("hand3d")
                hands, age = verified(packet, stamps, time.time_ns())
                times = tuple(packet["stamps"])
                if packet.get("source") == "stereo_landmarks":
                    if times != tuple(stamps):
                        raise HandStop("Landmarks and fast RGB exposures disagree")
                    if any(missing and not regions for missing, regions in
                           zip(packet["unresolved"], self.evidence, strict=True)):
                        raise HandStop("Missing single-view hand projection")
                    if hands and not all(self.evidence):
                        raise HandStop("Missing paired hand projections")
                elif "source" in packet or times[0] != row.get("sam_stamp"):
                    raise HandStop("Temporal and SAM exposures disagree")
                if any(packet["unresolved"]) and not self.present:
                    raise HandStop("Unlocalized hand lost its image evidence")
                if times != self.last_3d and any(a <= b for a, b in zip(times, self.last_3d)):
                    raise HandStop("Reordered 3D hand observation")
                if hands:
                    if self.route is None or self.pose is None:
                        raise HandStop("3D hand without checked route")
                    hit = self.route.temporal_intersection(hands, self.pose, age)
                    if hit is not None:
                        self.interrupt(hit, f"Temporal hand enters route: {hit}")
                verified(packet, stamps, time.time_ns())
                self.track_conflict(packet, hands, times)
                self.last_3d = times
            # A projection may straddle the deadline. Withhold the window
            # exactly as if the first poll had observed the same age.
            age = time.time_ns() - min(required)
            if age > FRESH_NS:
                if not recover or (max_age is not None and age > max_age):
                    raise HandStop("Hand observation expired during route check")
                self.stale = self.gap_hold = self.paused = True
            self.last = stamps
            self.sam_stamp = row.get("sam_stamp", 0)
            if type(self.sam_stamp) is not int or not 0 <= self.sam_stamp <= stamps[0]:
                raise HandStop("Invalid semantic exposure")
            if self.paused and not (self.polling_transit or self.gap_hold or self.lift_endpoint or workstation_hold):
                raise HandStop("Unresolved transit hold")
        except (OSError, ValueError, TypeError, HandStop) as exc:
            self.failed = f"hand_stop {time.time_ns()} {exc}"
            raise HandStop(self.failed) from exc


class GuardedPublisher:
    def __init__(self, guard, publisher):
        self.guard, self.publisher = guard, publisher

    def publish(self, message):
        self.guard.check()
        if self.guard.workstation and (self.guard.route is None or self.guard.pose is None):
            raise HandStop("No checked workstation sweep for publication")
        if (self.guard.revalidating_hand_clear and self.guard.present
                and not self.guard.visible_clear(self.guard.route)):
            self.guard.paused = True
            raise LiftHold("Fresh 3D separation required on the revalidated route")
        if (self.guard.paused and self.guard.observing and self.guard.polling_transit
                and self.guard.stop_only and self.guard.auto_resume and not self.guard.waiting_return):
            raise LiftHold("Observer publication withheld")
        if self.guard.paused and self.guard.grasp_test and (
            self.guard.polling_transit or self.guard.read_pair is not None and self.guard.route is not None
        ):
            raise LiftHold("Grasp test publication withheld")
        if self.guard.paused or self.guard.waiting_return:
            raise HandStop("Publication during hand hold")
        self.publisher.publish(message)
        self.guard.revalidating_hand_clear = False
        if self.guard.grasp_test:
            self.guard.set_hand_stop(False)


def relay(run, stream, *, any_hand=False, auto=False):
    gaps = 0
    path = state_path(run)
    tmp = path.with_suffix(".tmp")
    previous = None
    first = 0
    streak = 0
    ready = False
    recent = []
    side = []
    current = None

    def write(row):
        tmp.write_text(json.dumps(row))
        tmp.replace(path)

    try:
        for line in stream:
            row = json.loads(line)
            now = time.time_ns()
            # A late pair in an established automatic session can only
            # request a hold. Keep its original exposures and gap counter.
            max_age = MAX_GAP_NS if auto and ready else FRESH_NS
            if any_hand and (rectangles(row) or wrist_regions(row)):
                raise HandStop("Hand seen on fixed route")
            # A slower SAM3 detection adds a veto candidate without ever
            # extending the fast exposure lease or acknowledging a new frame.
            if row.get("semantic_only") is True:
                if (
                    not ready
                    or not current
                    or row.get("run") != run
                    or row.get("veto") is not False
                ):
                    raise HandStop("Hand before route readiness")
                validate(current, run, now, max_age=max_age)
                regions = wrist_regions(row)
                if any(t != row["stamps"][1] for t, *_ in regions):
                    raise HandStop("Wrong wrist exposure")
                if not rectangles(row) and not regions:
                    raise HandStop("Empty semantic hand event")
                exposure = min(row["stamps"])
                recent.append((now, rectangles(row), exposure, [None] * len(rectangles(row))))
                side.append((now, regions, exposure))
                current["first_hand_ns"] = min(current["first_hand_ns"], exposure)
                current["wrist"] = [b for _, seq, _ in side for b in seq]
                current["hands"] = [b for _, seq, _, _ in recent for b in seq]
                current["hand_shapes"] = [s for _, _, _, group in recent for s in group]
                write(current)
                print(json.dumps({"ready": True, "semantic_only": True}), flush=True)
                continue
            stamps = validate(row, run, now, max_age=max_age)
            hands = rectangles(row)
            regions = wrist_regions(row)
            if any(t != stamps[1] for t, *_ in regions):
                raise HandStop("Wrong wrist exposure")
            if (hands or regions) and not ready:
                raise HandStop("Hand during warmup")
            prior_age = None
            if previous is not None:
                if any(a <= b for a, b in zip(stamps, previous)):
                    raise HandStop("Repeated hand input")
                prior_age = now - min(previous)
                if prior_age > FRESH_NS:
                    if ready and (not auto or prior_age > MAX_GAP_NS):
                        raise HandStop(
                            f"Hand update gap after readiness: previous_age_ms={prior_age / 1e6:.1f}"
                        )
                    if ready:
                        # Persist the missed deadline even if the controller
                        # first polls after several fresh frames have arrived.
                        gaps += 1
                    streak = 0
            if not streak:
                first = stamps[0]
            streak += 1
            sam_stamp = row.get("sam_stamp", 0)
            if type(sam_stamp) is not int or not 0 <= sam_stamp <= stamps[0]:
                raise HandStop("Invalid SAM3 exposure")
            if not ready and streak >= 5 and sam_stamp >= first:
                ready = True
            if ready:
                recent = [entry for entry in recent if now - entry[0] <= FRESH_NS]
                if hands:
                    shapes = row.get("hand_shapes", [None] * len(hands))
                    if not isinstance(shapes, list) or len(shapes) != len(hands):
                        raise HandStop("Hand shape count mismatch")
                    recent.append((now, hands, min(stamps), shapes))
                side = [entry for entry in side if now - entry[0] <= FRESH_NS]
                if regions:
                    side.append((now, regions, min(stamps)))
                current = {
                    **row,
                    "any_hand": any_hand,
                    "gaps": gaps,
                    "first_hand_ns": min((entry[2] for entry in recent + side), default=min(stamps)),
                    "hands": [b for _, seq, _, _ in recent for b in seq],
                    "hand_shapes": [s for _, _, _, group in recent for s in group],
                    "wrist": [b for _, seq, _ in side for b in seq],
                }
                rectangles(current)
                write(current)
                validate(current, run, time.time_ns(), max_age=max_age)
            ack = {
                "age_ms": (now - min(stamps)) / 1e6,
                "prior_age_ms": None if prior_age is None else prior_age / 1e6,
                "streak": streak,
                "ready": ready,
            }
            print(json.dumps(ack), flush=True)
            previous = stamps
    except Exception as exc:
        write({"run": run, "veto": str(exc)})
        print(json.dumps({"error": str(exc)}), flush=True)
        raise
    else:
        write({"run": run, "veto": "Detector closed"})


if __name__ == "__main__":
    if sys.argv[1:] in (["relay"], ["relay-any"], ["relay-auto"]):
        relay(os.getcwd(), sys.stdin, any_hand=sys.argv[1] == "relay-any", auto=sys.argv[1] == "relay-auto")
    elif sys.argv[1:] in (["check"], ["check-any"]):
        Guard(os.environ["OPENARM_HAND_STOP"], any_hand=sys.argv[1] == "check-any").check()
    else:
        raise SystemExit(2)
