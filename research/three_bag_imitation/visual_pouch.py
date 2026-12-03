"""Register the printed film or its unprinted reverse in calibrated RGB-D images.

All positions are metres in the base frame. The prior selects an instance and
resolves the unprinted side's 180-degree ambiguity from the declared feed
direction. A prior alone never supplies a measurement.
"""
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation


WIDTH, LENGTH = .118, .168


class UnseenPouch(ValueError):
    pass


@dataclass
class PouchPose:
    center: np.ndarray
    rotation: np.ndarray

    @classmethod
    def from_matrix(cls, transform):
        return cls(transform[:3, 3].copy(), transform[:3, :3].copy())

    def matrix(self):
        transform = np.eye(4)
        transform[:3, :3], transform[:3, 3] = self.rotation, self.center
        return transform

    def boundary(self):
        # The heat seal has negligible thickness. Only the interior is filled.
        y, z = np.meshgrid(np.linspace(-.5, .5, 17), np.linspace(-.5, .5, 23))
        rim = np.minimum((.5-abs(y))*WIDTH, (.5-abs(z))*LENGTH)
        half = .0003 + .0067*np.clip(rim/.020, 0., 1.)
        front = np.c_[-half.ravel(), y.ravel()*WIDTH, z.ravel()*LENGTH]
        both = np.vstack([front, front*[-1., 1., 1.]])
        return both @ self.rotation.T + self.center


@dataclass
class ReleasedSupport:
    """Known deck and the front boundary of its rear support, in the base frame."""
    deck: float
    normal: np.ndarray
    offset: float

    def in_front(self, pose):
        return pose.center @ self.normal <= self.offset - .006

    def matches(self, pose, evidence):
        # A freely released bag can turn sharply as the fingers withdraw. Only
        # well-spread metric print inliers on a still-standing, supported bag
        # can associate that larger turn with the current frontmost bag.
        return (evidence['method']=='print_rgbd' and evidence['samples']>=15
                and evidence['rms_mm']<=3. and self.in_front(pose)
                and pose.rotation[2,2]>.62
                and abs(pose.boundary()[:,2].min()-self.deck)<.018)


def unproject(uv, depth, intrinsics, pose):
    xyz = np.c_[(uv[:, 0]-intrinsics[0, 2])/intrinsics[0, 0],
                (uv[:, 1]-intrinsics[1, 2])/intrinsics[1, 1], np.ones(len(uv))]
    return (xyz * depth[:, None]) @ pose[:3, :3].T + pose[:3, 3]


def photo_surface(pixels):
    # Photo coordinates are fractions of the entire original studio image.
    u = (pixels[:, 0]-.198)/.610
    v = (1.-pixels[:, 1]-.039)/.923
    width = WIDTH*(.985+.015*np.cos(2*np.pi*v)-.022*np.exp(-((v-.87)/.10)**2))
    rim = np.minimum(WIDTH*np.minimum(u, 1-u), LENGTH*np.minimum(v, 1-v))
    half = .0003+.0067*np.clip(rim/.020, 0., 1.)
    return np.c_[-half, width*(.5-u)+.0009*np.sin(2*np.pi*v), LENGTH*(v-.5)]


def fit_rigid(local, world, weights=None):
    w = np.full(len(local), 1/len(local)) if weights is None else weights/weights.sum()
    a, b = w@local, w@world
    u, _, vt = np.linalg.svd(((local-a)*w[:, None]).T @ (world-b))
    vt[-1] *= np.linalg.det(vt.T @ u.T)
    rot = vt.T @ u.T
    return PouchPose(b-rot@a, rot)


def pose_error(a, b):
    return (float(np.linalg.norm(a.center-b.center)),
            float(np.rad2deg(Rotation.from_matrix(a.rotation.T@b.rotation).magnitude())))


def full_welds(evidence):
    """Both full dimensions are resolved on the reverse face in a metric image."""
    spans = evidence.get('span_m', [])
    return (evidence.get('method') == 'reverse_rgbd' and len(spans) == 3
            and evidence.get('samples',0) >= 300 and spans[0] <= .012
            and WIDTH-.004 <= spans[1] <= WIDTH+.003 and LENGTH-.005 <= spans[2] <= LENGTH+.003)


def lateral_welds(evidence):
    """Both lateral welds are visible even when a finger covers a short end."""
    spans = evidence.get('span_m', [])
    sides = evidence.get('side_weld_spans_m', [])
    return (evidence.get('method') == 'reverse_rgbd' and evidence.get('samples',0) >= 300
            and len(spans) == 3 and len(sides) == 2 and min(sides) >= .055
            and spans[0] <= .016 and WIDTH-.0045 <= spans[1] <= WIDTH+.003
            and spans[2] >= .130 and evidence.get('prior_angle_deg',180.) < 14.)

class HeldWelds:
    """Keep one chunk of measured width during occlusion with continuous bilateral load."""

    def __init__(self):
        self.last = None
        self.repeated = False

    def observe(self, stamp, evidence, jaw_m, load_n):
        if (not lateral_welds(evidence) or evidence.get('prior_shift_mm',float('inf')) > 3.
                or evidence['prior_angle_deg'] > 3. or load_n < 1.):
            self.last = None
            self.repeated = False
            return
        self.repeated = bool(self.last is not None and .02 < stamp-self.last[0] <= 1.6
                         and abs(jaw_m-self.last[1]) < .0008)
        self.last = stamp, jaw_m, load_n

    def available(self, stamp, jaw_m, load_n, bilateral_seconds):
        if not self.repeated:
            return False
        last, width, force = self.last
        age = stamp-last
        return bool(0. < age <= 1.55 and bilateral_seconds >= age and abs(jaw_m-width)<.0008
                and .78*force <= load_n <= 1.25*force)


def carry_update_consistent(evidence):
    """A single partial view of the blank back cannot identify a large apparent in-grip slip."""
    if evidence['method'] != 'reverse_rgbd':
        return True
    large_change = evidence['prior_shift_mm'] > 22. or evidence['prior_angle_deg'] > 20.
    return not large_change or (full_welds(evidence) and evidence.get('cloud_support', 0) >= 6)


class FilmObserver:
    def __init__(self, template=None):
        photo = cv2.imread(str(template or Path(__file__).with_name('cod_snack_reference.jpg')), 0)
        if photo is None:
            raise ValueError("Printed pouch photograph unavailable")
        color = cv2.imread(str(template or Path(__file__).with_name('cod_snack_reference.jpg')))
        h,s,v = cv2.split(cv2.cvtColor(color,cv2.COLOR_BGR2HSV))
        yy,xx = np.nonzero(((h<11)|(h>168)) & (s>120) & (v>65))
        uv = np.c_[xx/color.shape[1],yy/color.shape[0]]
        uv = uv[(uv[:,0]>.201)&(uv[:,0]<.805)&(uv[:,1]>.039)&(uv[:,1]<.34)]
        red = photo_surface(uv[::3])
        _,idx = np.unique(np.rint(red/.0025), axis=0, return_index=True)
        self.red_seal = red[idx]
        self.sift = cv2.SIFT_create(contrastThreshold=.018)
        self.templates = []
        for width in (160, 270, 440):
            h, w = photo.shape
            im = cv2.resize(photo, (width, round(h*width/w)), interpolation=cv2.INTER_AREA)
            mask = np.zeros(im.shape, np.uint8)
            mask[round(.045*len(im)):round(.951*len(im)), round(.207*width):round(.80*width)] = 255
            keys, desc = self.sift.detectAndCompute(im, mask)
            self.templates.append((photo_surface(np.array([k.pt for k in keys])/[width, len(im)]), desc))
        self.matcher = cv2.BFMatcher(cv2.NORM_L2)

    def correspondences(self, rgb, z, k, extr, prior):
        optics = (prior.boundary()-extr[:3, 3]) @ extr[:3, :3]
        if np.min(optics[:, 2]) < .10:
            return None
        points = optics @ k.T
        uv = points[:, :2]/points[:, 2:]
        margin = int(np.ceil(.055*k[0, 0]/np.min(optics[:, 2])))
        h, w = z.shape
        x, y = np.maximum(0, np.floor(uv.min(0)).astype(int)-margin)
        x1, y1 = np.minimum([w, h], np.ceil(uv.max(0)).astype(int)+margin+1)
        if x1-x < 12 or y1-y < 12:
            return None
        rgb = rgb[y:y1, x:x1]
        z = z[y:y1, x:x1]
        patch = cv2.resize(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), None, fx=2., fy=2.)
        keys, descriptors = self.sift.detectAndCompute(patch, None)
        if descriptors is None or len(keys)<2:
            return None
        local, world = [], []
        for model_points, reference in self.templates:
            # Match from current image to the unique print. Several bags can
            # carry the same print; the encoder-predicted ROI identifies this one.
            for pair in self.matcher.knnMatch(descriptors, reference, k=2):
                if len(pair)!=2 or pair[0].distance >= .79*pair[1].distance:
                    continue
                hit = pair[0]
                xy = (np.array(keys[hit.queryIdx].pt)+.5)/2.-.5
                ix, iy = np.clip(np.rint(xy).astype(int), 0, [z.shape[1]-1, z.shape[0]-1])
                if not .14 < z[iy, ix] < 1.8:
                    continue
                local.append(model_points[hit.trainIdx])
                world.append(unproject((xy+[x,y])[None], z[iy, ix:ix+1], k, extr)[0])
        if len(local)<6:
            return None
        local, world = np.array(local), np.array(world)
        _, idx = np.unique(np.round(world/.0015), axis=0, return_index=True)
        return local[idx], world[idx]

    @staticmethod
    def printed(local, world, prior, cloud, released_support=None):
        rng = np.random.default_rng(739)
        best = np.zeros(len(local), bool)
        for _ in range(180):
            idx = rng.choice(len(local), 3, replace=False)
            a, b = local[idx[1:]]-local[idx[0]]
            if np.linalg.norm(np.cross(a,b)) < .00024:
                continue
            hypothesis = fit_rigid(local[idx], world[idx])
            distance, angle = pose_error(prior, hypothesis)
            if distance > .055 or angle > (67. if released_support is not None else 42.):
                continue
            if released_support is not None and not released_support.in_front(hypothesis):
                continue
            residual = np.linalg.norm(local@hypothesis.rotation.T+hypothesis.center-world, axis=1)
            inliers = residual < .0045
            if inliers.sum()>best.sum():
                best = inliers
        if best.sum()<6:
            return None
        a, b = local[best], world[best]
        if min(np.ptp(a[:, 1:], axis=0))<.028 or np.linalg.svd(a-a.mean(0), compute_uv=False)[1]<.015:
            return None
        supported = cloud.query(b)[0]<.020 if cloud is not None else np.zeros(len(b), bool)
        estimate = fit_rigid(a, b, 1.+.5*supported)
        residual = np.linalg.norm(a@estimate.rotation.T+estimate.center-b, axis=1)
        return estimate, dict(method='print_rgbd', samples=len(a), rms_mm=float(1000*np.sqrt(np.mean(residual**2))),
                              cloud_support=int(supported.sum()))

    @staticmethod
    def reverse(rgb, z, k, extr, prior, cloud):
        # The unprinted matte laminate has low-chroma warm reflectance. Fit
        # only a single connected patch and require both physical edge spans.
        if np.dot(extr[:3,3]-prior.center, prior.rotation[:,0]) < .025:
            return None
        hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
        mask = ((hsv[:,:,0]>=11)&(hsv[:,:,0]<=38)&(hsv[:,:,1]>=12)&(hsv[:,:,1]<64)
                &(z>.15)&(z<1.8))
        v, u = np.nonzero(mask)
        pts = unproject(np.c_[u,v], z[v,u], k, extr)
        relative = (pts-prior.center) @ prior.rotation
        keep = (np.abs(relative) < [.070,.100,.117]).all(1)
        selected = np.zeros(z.shape, np.uint8)
        selected[v[keep],u[keep]]=1
        count, labels, stats, _ = cv2.connectedComponentsWithStats(selected)
        if count<=1:
            return None
        component = 1+np.argmax(stats[1:,cv2.CC_STAT_AREA])
        pts = pts[labels[v,u]==component]
        if len(pts)<90:
            return None
        # The desk and gripper can touch the same image component as the bag.
        # The broad face must span one depth plane within the laminate thickness.
        offset = (pts-prior.center) @ prior.rotation[:,0]
        face = abs(offset-np.median(offset)) < .015
        for _ in range(2):
            if np.count_nonzero(face)<90:
                return None
            center = np.median(pts[face],axis=0)
            _,_,axes = np.linalg.svd(pts[face]-center,full_matrices=False)
            signed = (pts-center) @ axes[-1]
            face = abs(signed-np.median(signed[face])) < .0085
        pts = pts[face]
        if len(pts)<90:
            return None
        center = np.median(pts, axis=0)
        _,_,vt = np.linalg.svd(pts-center, full_matrices=False)
        normal = vt[-1] * np.sign(vt[-1]@prior.rotation[:,0])
        if abs(normal@prior.rotation[:,0])<.82:
            return None
        axis_y = prior.rotation[:,1]-normal*(normal@prior.rotation[:,1])
        axis_y /= np.linalg.norm(axis_y)
        basis = np.column_stack((axis_y, np.cross(normal,axis_y)))
        plane = (pts-center) @ basis
        rect = cv2.boxPoints(cv2.minAreaRect(plane.astype(np.float32)))
        edges = np.roll(rect,-1,axis=0)-rect
        edge = edges[np.argmax(np.linalg.norm(edges,axis=1))]
        long = basis @ (edge/np.linalg.norm(edge))
        long *= np.sign(long@prior.rotation[:,2])
        rot = np.column_stack((normal,np.cross(long,normal),long))
        coord = (pts-center) @ rot
        lo, hi = np.quantile(coord,[.003,.997],axis=0)
        size = hi-lo
        if not (.088<size[1]<.13 and .130<size[2]<.18 and size[0]<.023):
            return None
        offset=(lo+hi)*.5
        for axis, cross, length, transverse in ((1,2,WIDTH,LENGTH),(2,1,LENGTH,WIDTH)):
            # Locate the center from a visible long straight weld when the
            # opposite weld is partly behind a finger.
            if size[axis]<length-.024:
                return None
            if size[axis]<length-.006:
                edge_span = []
                for bound in (lo[axis],hi[axis]):
                    strip = coord[abs(coord[:,axis]-bound)<.0035,cross]
                    edge_span.append(float(np.ptp(strip)) if len(strip)>6 else 0.)
                if max(edge_span)<.40*transverse:
                    return None
                if max(edge_span)>1.25*min(edge_span):
                    offset[axis] = (lo[axis]+length/2 if edge_span[0]>edge_span[1] else hi[axis]-length/2)
        offset[0]=np.median(coord[:,0])-.006
        estimate=PouchPose(center+rot@offset,rot)
        supported=int(np.sum(cloud.query(pts[::8])[0]<.020)) if cloud is not None else 0
        sides = [coord[abs(coord[:,1]-edge)<.0035,2] for edge in (lo[1],hi[1])]
        return estimate, dict(method='reverse_rgbd', samples=len(pts), span_m=size.tolist(),cloud_support=supported,
                              side_weld_spans_m=[float(np.ptp(side)) if len(side)>6 else 0. for side in sides])

    def seal_points(self, rgb, z, k, extr, prior):
        h,s,v = cv2.split(cv2.cvtColor(rgb,cv2.COLOR_RGB2HSV))
        y,x = np.nonzero(((h<13)|(h>168)) & (s>95) & (v>55) & (z>.14) & (z<1.8))
        measured = unproject(np.c_[x,y],z[y,x],k,extr)
        local = (measured-prior.center) @ prior.rotation
        keep = (abs(local[:,0])<.042)&(abs(local[:,1])<.085)&(local[:,2]>.008)&(local[:,2]<.111)
        return measured[keep]

    def align_seal(self, views, prior, cloud):
        # Register the metric red end seal, including its curved lower border.
        # Points must cover the width and height of the print in the same view.
        usable = [p for p in views if len(p)>80 and np.ptp((p-prior.center) @ prior.rotation,axis=0)[1]>.076]
        if not usable:
            return None
        world = np.vstack(usable)
        _,idx = np.unique(np.rint(world/.0025),axis=0,return_index=True)
        world=world[idx]
        kd=cKDTree(world)
        model=self.red_seal
        tree=cKDTree(model)
        t=prior
        # Initialise translation from the patch, then recover its long edge,
        # tilt and normal by symmetric trimmed point registration.
        t=PouchPose(np.median(world,axis=0)-prior.rotation@np.median(model,axis=0),prior.rotation)
        for _ in range(45):
            distances, i = kd.query(model@t.rotation.T+t.center)
            reverse,j = tree.query((world-t.center)@t.rotation)
            a = distances<max(.0035,np.quantile(distances,.86))
            b = reverse<max(.0035,np.quantile(reverse,.86))
            target=np.vstack([world[i[a]],world[b]])
            weight=(1.+.5*(cloud.query(target)[0]<.020)) if cloud is not None else None
            update=fit_rigid(np.vstack([model[a],model[j[b]]]),target,weight)
            change,angle=pose_error(t,update)
            t=update
            if change<.000025 and angle<.025:
                break
        distances, _=kd.query(model@t.rotation.T+t.center)
        world_local=(world-t.center)@t.rotation
        reverse,_=tree.query(world_local)
        support=world_local[reverse<.006]
        if (np.mean(distances<.006)<.70 or np.mean(reverse<.006)<.72 or len(support)<45
                or min(np.ptp(support,axis=0)[1:]/[.09,.027])<1.):
            return None
        return t,dict(method='seal_rgbd',samples=len(support),rms_mm=float(1000*np.sqrt(np.mean(np.minimum(distances,.008)**2))),
                      cloud_support=(int(np.sum(cloud.query(world)[0]<.020)) if cloud is not None else 0))

    def measure(self, cameras, prior, pouch_xyz_m=(), *, released_support=None):
        if not np.isfinite(prior.matrix()).all():
            raise UnseenPouch("Invalid pouch search pose")
        points = np.asarray(pouch_xyz_m, dtype=float)
        if points.size and (points.ndim != 2 or points.shape[1] != 3 or not np.isfinite(points).all()):
            raise UnseenPouch("Invalid temporal pouch cloud")
        cloud = cKDTree(points) if points.size else None
        matches, backs, red = [], [], []
        for view in ('chest','left'):
            rgb, z, k, extr = [cameras[key] for key in (view+'_rgb',view+'_depth_m',view+'_K','base_from_'+view)]
            if (rgb.dtype != np.uint8 or z.ndim != 2 or rgb.shape != (*z.shape,3)
                    or k.shape != (3,3) or extr.shape != (4,4) or min(k[0,0], k[1,1]) <= 0
                    or not np.isfinite([*k.flat,*extr.flat]).all()):
                raise UnseenPouch("Invalid calibrated pouch camera")
            found = self.correspondences(rgb, z, k, extr, prior)
            if found is not None:
                matches.append(found)
            reverse = self.reverse(rgb, z, k, extr, prior, cloud)
            if reverse is not None:
                backs.append(reverse)
            red.append(self.seal_points(rgb,z,k,extr,prior))
        candidates = []
        if matches:
            a,b = [np.concatenate(group) for group in zip(*matches)]
            if len(a)>=6:
                printed = self.printed(a,b,prior,cloud,released_support)
                if printed is not None:
                    candidates.append(printed)
        if not candidates:
            seal = self.align_seal(red,prior,cloud)
            if seal is not None:
                candidates.append(seal)
        candidates.extend(backs)
        if not candidates:
            raise UnseenPouch("Insufficient RGB-D coverage of the pouch print or reverse edges")
        estimate, stats = candidates[0]
        if any(d>.022 or a>15 for d,a in [pose_error(estimate,other) for other,_ in candidates[1:]]):
            raise UnseenPouch("Independent pouch face observations disagree")
        distance,angle = pose_error(prior,estimate)
        relaxed = (released_support is not None and released_support.matches(estimate,stats)
                   and distance <= .050 and angle <= 65.)
        if (distance>.050 or angle>38.) and not relaxed:
            raise UnseenPouch("Pouch association ambiguous at the predicted gripper position")
        return estimate, dict(**stats,shelf_reacquired=bool(relaxed and angle>38.),
                              prior_shift_mm=distance*1000,prior_angle_deg=angle,
                              temporal_pouch_voxels=len(pouch_xyz_m))
