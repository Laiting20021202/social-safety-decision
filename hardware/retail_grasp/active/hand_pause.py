"""Rebuild a stopped transit only after fresh independent camera evidence."""

import time

import numpy as np

from active.hand_stop import HandStop


class Clearance:
    def __init__(self):
        self.reset()

    def reset(self):
        self.since = None
        self.pairs = 0
        self.last = (0, 0)
        self.semantic = set()

    def update(self, now, stamps, semantic, blocked):
        if blocked:
            self.reset()
            return False
        if self.since is None:
            self.since = now
        if not all(t > prev for t, prev in zip(stamps, self.last)):
            return False
        self.last = tuple(stamps)
        self.pairs += 1
        if self.since < semantic <= stamps[0]:
            self.semantic.add(semantic)
        return (
            self.pairs >= 6
            and now - self.since >= 1_000_000_000
            and len(self.semantic) >= 2
            and now - semantic <= 2_000_000_000
        )


def wait_clear(task, player, guard, report):
    if not guard.polling_transit or task.sweep is None or guard.route is not task.sweep:
        raise HandStop("Hand hold outside validated transit")
    report("hand_route_hold", phase=task.phase)
    print("人手可能進入後續路段。暫停送出，等待雙鏡重新確認後驗路。", flush=True)
    window = Clearance()
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline:
        task.node.pump(0.02)
        actual, velocity = player.feedback(observe=False)
        if player.grip is not None:
            player.grip.check(task.node.finger_sample)
        if not np.isfinite(velocity).all() or not np.isfinite(actual).all():
            raise HandStop("Invalid hold feedback")
        camera = task.vision
        if (
            not camera.enabled
            or camera.blocked(actual)
            or not camera.fresh_pair(synchronized=True)
        ):
            raise HandStop("Camera coverage lost during hand hold")
        blocked = guard.conflict is True or max(map(abs, velocity[:-1])) > 0.045
        if not window.update(time.time_ns(), guard.last, guard.sam_stamp, blocked):
            continue
        guard.check()
        if guard.conflict is True:
            window.reset()
            continue
        guard.paused = False
        # A visible but separated hand still needs a checked volume during
        # the stationary solve. The next validate() replaces it before send.
        if not guard.present:
            guard.route = None
        guard.checked = task.sweep = None
        task.coverage_hint = None
        player.lease.resume = None
        player.command = (*actual[:-1], player.command[-1])
        player.brake_pose = actual[:-1]
        player.scene_resumes += 1
        report(
            "hand_route_recheck",
            phase=task.phase,
            pairs=window.pairs,
            masks=len(window.semantic),
            epoch=player.scene_resumes,
        )
        return actual, velocity
    raise HandStop("Hand clearance not confirmed within 30 s")
