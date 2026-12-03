"""Consume fresh registered observations and replan from an actual stationary hold."""
from collections import deque
import json
import time

import numpy as np

from pouch_pose import ObservationPending, observed_height, seat_shift, shifted_joints
from trajectory_profile import Profile


class SceneGuard:
    def __init__(self):
        self.stamp = self.intrusion = self.last_hand = self.last_unlocated = 0
        self.digest = None
        self.clear_since = None
        self.bounds = None
        self.valid = False
        self.history = deque(maxlen=18)
        self.lift_history = deque(maxlen=18)
        self.generation = 0
        self.unlocated_hand = False

    def receive(self, msg, now=None):
        now = time.time_ns() if now is None else now
        try:
            obj = json.loads(msg.data)
            stamp = int(obj['stamp_ns'])
            if stamp <= self.stamp:
                return
            if (obj.get('valid') is not True or obj.get('frame_id') != 'openarm_body_link0'
                    or not -30_000_000 <= now-stamp <= 500_000_000):
                raise ValueError('missing fresh registered frames')
            digest = obj['calibration_sha256']
            if len(digest) != 64 or (self.digest and digest != self.digest):
                raise ValueError('registration changed')
            self.digest = digest
            last = obj['last_intrusion_ns']
            if type(last) is not int or not 0 <= last <= stamp or type(obj['hand']) is not bool:
                raise ValueError('invalid intrusion observation')
            if (self.stamp and stamp - self.stamp > 500_000_000) or last > self.intrusion:
                self.clear_since = None
                self.history.clear()
                self.lift_history.clear()
                self.generation += 1
            self.stamp, self.intrusion = stamp, max(last,self.intrusion)
            self.valid = True
            hand_tick,unknown_tick = int(obj['last_hand_ns']),int(obj['last_unlocated_ns'])
            if not 0 <= unknown_tick <= hand_tick <= stamp:
                raise ValueError('invalid hand event timestamps')
            if unknown_tick > self.last_unlocated:
                self.last_unlocated = unknown_tick
                self.unlocated_hand = True
            if hand_tick > self.last_hand:
                self.last_hand = hand_tick
                box = np.asarray(obj.get('hand_bounds'),dtype=float)
                if box.shape == (2,3) and np.isfinite(box).all() and (box[1] >= box[0]).all():
                    self.bounds = box if self.bounds is None else np.array([
                        np.minimum(self.bounds[0],box[0]),np.maximum(self.bounds[1],box[1])])
                else:
                    self.unlocated_hand = True
            if obj['hand']:
                self.clear_since = None
            else:
                self.clear_since = stamp if self.clear_since is None else self.clear_since
                if obj.get('cap_points'):
                    self.history.append((stamp,obj['cap_points']))
                if obj.get('raised_cap_points'):
                    self.lift_history.append((stamp,obj['raised_cap_points']))
        except (KeyError, TypeError, ValueError, OverflowError):
            self.valid = False
            self.clear_since = None
            self.history.clear()
            self.lift_history.clear()
            self.generation += 1

    def clear(self, now=None):
        now = time.time_ns() if now is None else now
        return (self.valid and self.clear_since is not None and
                -30_000_000 <= now-self.stamp <= 500_000_000 and self.stamp-self.clear_since >= 650_000_000)

    def grasp_shift(self, route, number, actual_tip, now):
        packet = route['packets'][number-1]
        samples = [observed_height(pts,actual_tip,np.asarray(packet['feed_rotation'])[:,2])
                   for stamp,pts in self.history if 0 <= now-stamp <= 650_000_000]
        return seat_shift(packet,route['grasp_offset_packet_m'],samples)

    def seal_in_gripper(self, tip, now, *, raised=False):
        observations = self.lift_history if raised else self.history
        centers = []
        for stamp, points in observations:
            if 0 <= now-stamp <= 500_000_000:
                xyz = np.asarray(points, dtype=float)
                if xyz.ndim == 2 and xyz.shape[1] == 3 and len(xyz) >= 16 and np.isfinite(xyz).all():
                    centers.append(np.median(xyz, axis=0))
        if len(centers) < 3 or np.linalg.norm(np.ptp(centers[-3:], axis=0)) > .006:
            raise ObservationPending('待右爪靜止後取得三筆一致的紅封口深度')
        return tip[:3,:3].T @ (np.median(centers[-3:],axis=0) - tip[:3,3])


def detour(start, targets, tip, limits, checked, profile):
    """Try continuous Cartesian offsets on the remaining path, keeping the wrist orientation."""
    xyz = np.asarray([tip(q)[:3,3] for q in [start,*targets]])
    arc = np.r_[0.,np.cumsum(np.linalg.norm(np.diff(xyz,axis=0),axis=1))]
    if arc[-1] < .055:
        return None
    # Subdivide sparse references before displacing them. Endpoints and the
    # grasp orientation at every original knot are preserved by the local IK.
    waypoints = []
    for a,b,t0,t1 in zip([start,*targets[:-1]],targets,arc,arc[1:]):
        n = max(1,int(np.ceil((t1-t0)/.025)))
        for k in range(1,n+1):
            w=k/n
            waypoints.append((np.asarray(a)*(1-w)+np.asarray(b)*w,(t0+(t1-t0)*w)/arc[-1]))
    for offset in ([0,-.045,.040],[0,.045,.040],[-.035,0,.060]):
        try:
            candidate = [shifted_joints(q, np.asarray(offset)*np.sin(np.pi*u)**2,
                                        tip,limits,joint_bound=.42) for q,u in waypoints]
        except ValueError:
            continue
        path = profile(start,candidate)
        if checked(path):
            return candidate
    return None


def check_observer():
    import rclpy
    from std_msgs.msg import String
    rclpy.init()
    node = rclpy.create_node('retail_observation_preflight')
    guard = SceneGuard()
    topic = '/cod_grasp/observations'
    node.create_subscription(String,topic,guard.receive,1)
    end = time.monotonic()+5.
    try:
        while time.monotonic() < end:
            rclpy.spin_once(node,timeout_sec=.05)
            if guard.clear() and node.count_publishers(topic)==1:
                print('已收到兩路即時 RGB-D 觀測，手已離開，背板已定位。')
                return
        raise SystemExit('缺少雙機位連續淨空與背板定位回報。請先檢查 observe 終端和已驗證的相機外參。')
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    check_observer()
