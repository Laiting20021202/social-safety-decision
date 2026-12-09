"""Read two existing domain-4 D415 streams. Publish observations only."""
import argparse
import hashlib
import json
import time
from pathlib import Path

import cv2
import numpy as np

TOPIC = '/cod_grasp/observations'
CAMERAS = ('camera1', 'fixed_left')
BASE = 'openarm_body_link0'
FRESH = .5
PNG = b'\x89PNG\r\n\x1a\n'


def registration(path, camera='chest', *, verify_survey=False):
    from camera_registration import CAMERAS as SITE_CAMERAS
    name, serial = SITE_CAMERAS[camera]
    frames = {name+'_color_optical_frame'}
    if camera == 'chest':
        frames.add('d415_color_optical_frame')
    cfg = json.loads(path.read_text())
    t = np.asarray(cfg['base_from_camera'], dtype=float)
    if (cfg.get('serial') != serial or cfg.get('parent') != BASE
            or cfg.get('frame') not in frames
            or cfg.get('fit_count', 0) < 4 or cfg.get('holdout_count', 0) < 3
            or not 0 <= cfg.get('max_error_m', np.inf) <= .015 or t.shape != (4,4)
            or not np.isfinite(t).all() or not np.allclose(t[3], [0,0,0,1])
            or not np.allclose(t[:3,:3].T @ t[:3,:3], np.eye(3), atol=1e-5)
            or not np.isclose(np.linalg.det(t[:3,:3]), 1.)):
        raise ValueError(f'{name} D415 需要有獨立檢核點的基座外參')
    if verify_survey:
        from camera_registration import fit_registration
        survey=cfg.get('survey')
        if not isinstance(survey,dict) or survey.get('serial')!=serial or survey.get('frame')!=cfg['frame']:
            raise ValueError(f'{name} 缺少可重新核對的實測點列，請執行 calibrate-camera')
        digest=hashlib.sha256(json.dumps(survey,sort_keys=True).encode()).hexdigest()
        fit=fit_registration(survey)
        if (digest!=cfg.get('survey_sha256') or not np.allclose(t,fit['base_from_camera'],atol=1e-9,rtol=0)):
            raise ValueError(f'{name} 外參與實測點列不符，請重新標定')
    return t


def base_points(mask, mm, k, transform):
    y,x = np.nonzero(mask & (mm > 150) & (mm < 1600))
    z = mm[y,x] * .001
    xyz = np.column_stack(((x-k[0,2])*z/k[0,0], (y-k[1,2])*z/k[1,1], z))
    return xyz @ transform[:3,:3].T + transform[:3,3]


def cap_surfaces(bgr, mm, k, transform, packet):
    # The same seal is observed at the stationary pickup and at the top of
    # the first vertical lift, before any deliberate change in wrist orientation.
    from pouch_pose import LENGTH_M
    h,s,v = cv2.split(cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV))
    mask = ((h < 11) | (h > 168)) & (s > 100) & (v > 70)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype('u1'), connectivity=8)
    axis = np.asarray(packet['feed_rotation'])[:,2]
    expected = packet['feed_center_m'] + axis*(LENGTH_M/2-.012)
    centers = (expected, expected + [0., 0., .12])
    hits = [[], []]
    for i in range(1,count):
        if stats[i,cv2.CC_STAT_AREA] < 22:
            continue
        pts = base_points(labels == i, mm, k, transform)
        for center, matches in zip(centers, hits):
            local = pts[(np.abs(pts-center) < [.042,.048,.074]).all(axis=1)]
            if len(local) >= 22 and .022 < np.ptp(local[:,2]) < .14:
                matches.append(local)
    def sample(matches):
        if len(matches) != 1:
            return []
        pts = matches[0]
        return pts[np.linspace(0,len(pts)-1,min(320,len(pts)),dtype=int)].round(5).tolist()
    return tuple(sample(group) for group in hits)


def observe_board(mm, k, transform, fixture):
    """Fit the exposed upper backboard across its width. Reject a hidden or tilted support."""
    stride = 4
    sample_k = k.copy()
    sample_k[:2] /= stride
    cloud = base_points(np.ones_like(mm[::stride,::stride],dtype=bool), mm[::stride,::stride], sample_k, transform)
    board, deck = fixture['board_x_m'], fixture['deck_z_m']
    pts = cloud[(np.abs(cloud[:,0]-board)<.052) & (np.abs(cloud[:,1]+.13)<.142) &
                (cloud[:,2]>deck+.17) & (cloud[:,2]<deck+.255)]
    if len(pts) < 35:
        raise ValueError('貨架背板遮蔽或已離開登錄位置')
    coeff = None
    for _ in range(3):
        if len(pts) < 30 or np.ptp(pts[:,1]) < .11 or np.ptp(pts[:,2]) < .045:
            raise ValueError('insufficient visible backboard extent')
        design = np.c_[pts[:,1]+.13, pts[:,2]-deck-.21, np.ones(len(pts))]
        coeff = np.linalg.lstsq(design,pts[:,0],rcond=None)[0]
        err = np.abs(design @ coeff-pts[:,0])
        pts = pts[err <= max(.004, 2.*np.median(err))]
    if abs(coeff[2]-board) > .012 or np.linalg.norm(coeff[:2]) > np.tan(np.deg2rad(6)):
        raise ValueError('貨架背板位移或傾倒，等待支撐面重新定位')
    return coeff.tolist()


class HandRegion:
    """A lost detection needs visible background behind the last occupied pixels."""
    def __init__(self):
        self.occupied = None
        self.background = None
        self.unmeasured = None

    def update(self, masks, depth):
        valid = (depth > 150) & (depth < 1800)
        if self.occupied is None:
            self.occupied = np.zeros_like(depth)
            self.background = np.zeros_like(depth)
            self.unmeasured = np.zeros_like(depth, dtype=bool)
        if depth.shape != self.occupied.shape:
            raise ValueError('camera resolution changed while watching the workspace')
        covered = np.zeros_like(valid)
        for mask in masks:
            if mask is None or mask.shape != depth.shape:
                raise ValueError('hand mask unavailable')
            covered |= np.asarray(mask, dtype=bool)
        # A hand may be recognised in RGB before there is a single usable
        # depth pixel. Keep those pixels until the previously visible background
        # returns, or a later measured hand provides positive withdrawal depth.
        self.unmeasured |= covered & ~valid
        returned = (~covered & valid & (self.background > 0) &
                    (depth.astype('i4') >= self.background.astype('i4') - 12))
        self.unmeasured[returned | (covered & valid)] = False
        self.occupied[covered & valid] = depth[covered & valid]
        if np.mean(valid) < .15:
            raise ValueError('insufficient workspace depth')
        old = self.occupied > 0
        if np.any(old):
            free = old & valid & (depth.astype('i4') > self.occupied.astype('i4') + 35)
            self.occupied[free] = 0
        for mask in masks:
            inside = np.asarray(mask, dtype=bool)
            seen = inside & valid
            if seen.sum() < 12 or seen.sum() < .65*inside.sum():
                raise ValueError('hand depth occluded')
        background = ~covered & valid & ~self.unmeasured & (self.occupied == 0)
        self.background[background] = depth[background]
        return bool(masks) or np.count_nonzero((self.occupied > 0) | self.unmeasured) >= 12


def load_hand_detectors():
    """Each optical view has its own landmark and optical-flow history."""
    from realtime_safety.edgetam_tracker.hand_semantic_gate import MediaPipeHandDetector, MediaPipeHandDetectorConfig
    detectors = []
    try:
        for _ in CAMERAS:
            detector = MediaPipeHandDetector(MediaPipeHandDetectorConfig(maximum_hands=4, static_image_mode=True))
            detectors.append(detector)
            detector.load()
    except BaseException:
        for detector in detectors:
            detector.close()
        raise
    return detectors


def main():
    import message_filters
    import rclpy
    from rclpy.node import Node
    from rclpy.qos import qos_profile_sensor_data as qos
    from sensor_msgs.msg import CameraInfo, CompressedImage
    from std_msgs.msg import String
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--calibration', required=True, type=Path)
    args = parser.parse_args()
    transform = registration(args.calibration)
    digest = hashlib.sha256(args.calibration.read_bytes()).hexdigest()
    route = json.loads(Path(__file__).with_name('taught-route.json').read_text())
    packet = route['packets'][0]
    detectors = load_hand_detectors()
    rclpy.init()
    node = Node('retail_rgbd_observer')
    pub = node.create_publisher(String,TOPIC,1)
    regions = [HandRegion(), HandRegion()]
    last_intrusion = last_hand = last_unlocated = 0
    last_bounds = None
    topics = [(CompressedImage,'/color/image_raw/compressed'),(CompressedImage,'/aligned_depth_to_color/image_raw/compressedDepth'),(CameraInfo,'/color/camera_info')]
    subs = [message_filters.Subscriber(node, cls, '/camera/'+cam+suffix, qos_profile=qos)
            for cam in CAMERAS for cls,suffix in topics]
    sync = message_filters.ApproximateTimeSynchronizer(subs, queue_size=6, slop=.10)
    def process(*msgs):
        nonlocal last_intrusion, last_hand, last_unlocated, last_bounds
        ticks = [m.header.stamp.sec*10**9+m.header.stamp.nanosec for m in msgs]
        stamp = min(ticks)
        state = dict(stamp_ns=stamp, frame_id=BASE, calibration_sha256=digest, valid=False,
                     hand=True, last_intrusion_ns=last_intrusion, hand_bounds=None, cap_points=[])
        detected = []
        try:
            if not -.03 <= time.time()-stamp*1e-9 <= FRESH:
                raise ValueError('stale camera pair')
            blocked = False
            for i,cam in enumerate(CAMERAS):
                group = msgs[3*i:3*i+3]
                if (max(ticks[3*i:3*i+3])-min(ticks[3*i:3*i+3]) > 25_000_000 or
                        any(m.header.frame_id != cam+'_color_optical_frame' for m in group)):
                    raise ValueError('unregistered or unsynchronized optical frame')
                rgb, dep, info = group
                raw = bytes(dep.data)
                start = raw[:20].find(PNG)
                if start not in (0,12) or '16UC1' not in dep.format:
                    raise ValueError('unknown depth format')
                mm = cv2.imdecode(np.frombuffer(raw[start:],'u1'),cv2.IMREAD_UNCHANGED)
                bgr = cv2.imdecode(np.frombuffer(rgb.data,'u1'),cv2.IMREAD_COLOR)
                if mm is None or bgr is None or mm.dtype != np.uint16 or mm.shape != (info.height,info.width) or bgr.shape[:2] != mm.shape:
                    raise ValueError('mismatched RGB-D images')
                k = np.asarray(info.k).reshape(3,3)
                if (not np.isfinite(k).all() or min(k[0,0],k[1,1]) <= 0 or
                        not np.allclose(k[2], [0.,0.,1.]) or
                        not np.allclose(np.asarray(info.d), 0., atol=1e-8)):
                    raise ValueError('expected calibrated rectilinear D415 color intrinsics for aligned depth')
                masks = [h.mask for h in detectors[i].infer_rgb(cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB))]
                detected.append(bool(masks))
                try:
                    blocked |= regions[i].update(masks,mm)
                except ValueError:
                    if masks:
                        last_hand = last_unlocated = stamp
                    raise
                if i == 0:
                    chest_depth, chest_k = mm, k
                    state['cap_points'], state['raised_cap_points'] = cap_surfaces(bgr, mm, k, transform, packet)
                    if masks:
                        pts = base_points(np.logical_or.reduce(masks), mm, k, transform)
                        state['hand_bounds'] = [pts.min(axis=0).tolist(),pts.max(axis=0).tolist()]
            if any(detected):
                this_box = state['hand_bounds']
                # Retain the last hand episode in clear messages as well. A DDS
                # reader can miss the short frame in which a hand was visible.
                if stamp-last_hand > 650_000_000:
                    last_bounds = None
                if this_box is not None:
                    lo,hi = np.asarray(this_box)
                    if last_bounds is not None:
                        lo,hi = np.minimum(lo,last_bounds[0]),np.maximum(hi,last_bounds[1])
                    last_bounds = [lo.tolist(),hi.tolist()]
                if detected[1] and not detected[0]:
                    last_unlocated = stamp
                last_hand = stamp
            if blocked:
                last_intrusion = stamp
            state['backboard_plane'] = observe_board(chest_depth,chest_k,transform,route['fixture'])
            if time.time()-stamp*1e-9 > FRESH:
                raise ValueError('late detector inference')
            state.update(valid=True,hand=blocked)
        except (ValueError, RuntimeError, cv2.error) as error:
            state['reason'] = str(error)
            last_intrusion = stamp
            if any(detected) and last_hand != stamp:
                last_hand = last_unlocated = stamp
        state.update(last_intrusion_ns=last_intrusion,last_hand_ns=last_hand,
                     last_unlocated_ns=last_unlocated,hand_bounds=last_bounds)
        pub.publish(String(data=json.dumps(state,allow_nan=False)))
    sync.registerCallback(process)
    try:
        rclpy.spin(node)
    finally:
        for detector in detectors:
            detector.close()
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
