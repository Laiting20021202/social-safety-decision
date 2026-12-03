"""Independent Isaac measurements of bags placed on the surveyed shelf."""
import math
import re

import numpy as np



POUCH_PATH = re.compile(r"/Pouch([1-9][0-9]*)/")
HOLD_SECONDS = 0.25
MAX_TILT_DEG = 60.0
MIN_CENTER_HEIGHT_M = 0.040


def previous_contact(active, pair):
    """Identify a robot link touching exactly one earlier, numbered bag."""
    links = pair.split("|")
    if len(links) != 2 or sum("/OpenArm/" in link for link in links) != 1:
        return None
    ids = POUCH_PATH.findall(pair)
    if len(ids) == 1 and 0 < int(ids[0]) < active:
        return int(ids[0])
    return None


def supporting_pouch(active, pair):
    """A carried or newly placed pouch may touch an earlier flexible pouch."""
    links = pair.split("|")
    if len(links) != 2:
        return None
    first, second = (POUCH_PATH.findall(link) for link in links)
    if len(first) != 1 or len(second) != 1:
        return None
    earlier, later = sorted((int(first[0]), int(second[0])))
    return earlier if earlier < active and later == active else None


class StandingAudit:
    """Observe prior bags at 30 Hz. A sustained fall is latched even after recovery."""

    def __init__(self, fixture, hz=120):
        self.deck = fixture["deck_z_m"]
        self.board = fixture["board_x_m"]
        self.hz = hz
        self.fell = {}
        self.samples = {}
        self.pending = {}
        self.last_tick = {}
        self.worst = {}
        self.gaps = {}

    def sample(self, tick, active_index, poses):
        if not 0 <= active_index <= len(poses):
            raise ValueError("Missing a previously shelved bag pose")
        for number, pose in enumerate(poses[:active_index], 1):
            previous = self.last_tick.get(number)
            if previous is not None and tick <= previous:
                raise ValueError("Non-advancing shelf audit")
            x, y, z, w, qx, qy, qz = map(float, pose)
            norm = w*w + qx*qx + qy*qy + qz*qz
            if not math.isfinite(x + y + z + norm) or not 0.99 < norm < 1.01:
                raise ValueError("Invalid recorded shelf pose")
            up = 1.0 - 2.0 * (qx*qx + qy*qy) / norm
            tilt = math.degrees(math.acos(min(1.0, max(-1.0, up))))
            height = z - self.deck
            self.samples[number] = self.samples.get(number, 0) + 1
            bounds = self.worst.setdefault(number, dict(max_tilt_deg=tilt, min_center_above_deck_m=height))
            bounds["max_tilt_deg"] = max(bounds["max_tilt_deg"], tilt)
            bounds["min_center_above_deck_m"] = min(bounds["min_center_above_deck_m"], height)

            # DisplayFoam is 204 by 300 mm, centered at (board-102 mm, -130 mm).
            reason = None
            if not (self.board - .210 <= x <= self.board + .006 and -.286 <= y <= .026):
                reason = "left shelf footprint"
            elif height < MIN_CENTER_HEIGHT_M or tilt > MAX_TILT_DEG:
                reason = "lying down or tipping over"
            gap = previous is not None and (tick-previous)/self.hz > .08
            if gap:
                self.gaps[number] = self.gaps.get(number, 0) + 1
            if reason is None or gap:
                self.pending.pop(number, None)
            if reason is not None:
                began = self.pending.setdefault(number, tick)
                if (tick-began)/self.hz >= HOLD_SECONDS and number not in self.fell:
                    self.fell[number] = dict(tick=tick, from_tick=began, reason=reason)
            self.last_tick[number] = tick
        return self.fell

    def report(self):
        return dict(samples=self.samples, gaps_over_80ms=self.gaps, excursions=self.worst, falls=self.fell, tilt_limit_deg=MAX_TILT_DEG,
                    minimum_center_above_deck_m=MIN_CENTER_HEIGHT_M, persistence_s=HOLD_SECONDS)


def audit_trace(trace, fixture, hz=120):
    monitor = StandingAudit(fixture, hz)
    for tick, active, _, _, poses, _ in trace:
        monitor.sample(tick, active, poses)
    return monitor


def supported_shelf_pose(center, rotation, deck, board, row_y):
    """Optical handoff to the next bag after inspection of the released film."""
    x, y, z = np.asarray(center)
    R = np.asarray(rotation)
    # The known 118 by 168 mm packet and metric lower weld tolerate some curl.
    bottom = z - np.dot(np.abs(R[2]), [.008, .059, .084])
    return bool(np.isfinite([x,y,z,*R.flat]).all() and R[2,2] >= .5
                and z-deck >= MIN_CENTER_HEIGHT_M and abs(bottom-deck) <= .020
                and board-.204 <= x <= board+.006 and -.280 <= y <= .020
                and abs(y-row_y) <= .059)


def contact_outcome(trial, monitor, row_y, limits):
    """Separate final display quality from a successful placement followed by a harmless brush."""
    previous = []
    unexpected = []
    for active, phase, pair in [*trial.get("previous_pouch_contacts", []), *trial.get("unexpected_packet_contacts", [])]:
        if previous_contact(active, pair) is None:
            unexpected.append((active, phase, pair))
        else:
            previous.append((active, phase, pair))
    supports = set()
    for phase in trial.get("phases", []):
        active = phase["bag"]
        for pair, count in phase.get("contacts", {}).items():
            number = supporting_pouch(active, pair)
            if count and number is not None:
                supports.add((active, phase["phase"], number))
    supports.update(tuple(event) for event in trial.get("shelved_bag_support_contacts", []))
    touched = {previous_contact(active, pair) for active, _, pair in previous}
    touched.update(number for _, _, number in supports)
    bags = trial["bag_results"]
    inspected = {r["bag"]: r for r in trial["visual_observations"] if r.get("usable") and r["phase"] == "row_inspection"}
    released = {r["bag"] for r in trial["grip_events"] if r["event"] == "opening_verified"}
    geometry = ("facing", "row_y", "lean", "side_tilt", "bottom")
    display = bool(len(bags) == 3 and trial.get("row_order_and_spread_passed") and
                  all(all(b["checks"][k] for k in geometry) for b in bags))
    row_observed = released == {1, 2, 3} and set(inspected) == released and len(bags) == 3
    qualified = row_observed
    centers = []
    unaffected_y = []
    for bag in bags:
        number = bag["bag"]
        center = bag["center_m"]
        if number in touched:
            # For a moved earlier pouch, judge its own placement before it was touched.
            observed = inspected.get(number)
            if not monitor.samples.get(number):
                qualified = False
            if observed is not None and supported_shelf_pose(observed["center_m"], observed["rotation"],
                                                           monitor.deck, monitor.board, row_y):
                center = observed["center_m"]
                required = ("lift", "pinch", "filled_lower_grip", "bottom", "deck_load", "stable")
                qualified &= all(bag["checks"][k] for k in required)
            else:
                qualified &= bag["passed"]
                unaffected_y.append(center[1])
        else:
            qualified &= bag["passed"]
            unaffected_y.append(center[1])
        centers.append(center)
    if not trial.get("row_order_and_spread_passed") and qualified:
        # A properly placed, subsequently brushed survivor does not have to
        # keep its original lateral alignment. Slots still progress frontward.
        qualified &= bool(centers) and np.all(-np.diff(np.asarray(centers)[:,0]) >= limits["minimum_depth_spacing_m"])
        if len(unaffected_y) > 1:
            qualified &= np.ptp(unaffected_y) <= limits["maximum_row_y_spread_m"]
    supplied = trial["supply_events"]
    observed = all(monitor.samples.get(n, 0) >= 30 for n in (1, 2)) and not monitor.gaps
    complete = (qualified and observed and not monitor.fell and not unexpected and not trial.get("failure_reason")
                and not trial.get("visitor_contacts") and not trial.get("arm_fixture_or_self_contacts")
                and len(supplied) == 3 and all(s.get("long_edge_on_table") for s in supplied)
                and trial.get("return_joint_max_error_rad", math.inf) < limits["maximum_return_joint_error_rad"])
    return dict(task_completed=bool(complete), display_quality_passed=display if row_observed else None,
                previous_pouch_contacts=previous, shelved_bag_support_contacts=sorted(supports),
                unexpected_packet_contacts=unexpected, earlier_pouches_standing=monitor.report())
