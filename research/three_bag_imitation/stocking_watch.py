"""Independent dual RGB-D observer and hold state for simulated stocking."""
import json
import os
from pathlib import Path
import time
from uuid import uuid4

import numpy as np

from stocking_planner import publish

# A monitored opening on the positive-Y side of the simulated shelf.
# It lies outside the nominal travel of either arm and is visible from the rig.
ENTRY_MIN = np.array([.196, .055, .237])
ENTRY_MAX = np.array([.268, .095, .282])
RAYS = np.array(np.meshgrid(*(np.linspace(lo, hi, 5) for lo,hi in zip(ENTRY_MIN,ENTRY_MAX)))).reshape(3,-1).T


def monitor_opening(mm, intrinsic, pose):
    sampled = mm[::3,::3]
    ys,xs = np.nonzero((sampled > 150) & (sampled < 1800))
    z = sampled[ys,xs]*.001
    optic = np.c_[(xs*3-intrinsic[0,2])*z/intrinsic[0,0],
                  (ys*3-intrinsic[1,2])*z/intrinsic[1,1], z]
    points = optic @ pose[:3,:3].T + pose[:3,3]
    inside = points[((points >= ENTRY_MIN) & (points <= ENTRY_MAX)).all(axis=1)]
    lens = (RAYS-pose[:3,3]) @ pose[:3,:3]
    projected = lens @ intrinsic.T
    u,v = np.rint(projected[:,:2]/projected[:,2:]).astype(int).T
    seen = (lens[:,2]>.15)&(u>=0)&(u<mm.shape[1])&(v>=0)&(v<mm.shape[0])
    idx = np.flatnonzero(seen)
    seen[idx] &= mm[v[idx],u[idx]]*.001 > lens[idx,2]+.012
    return inside, seen


class Vision:
    def __init__(self):
        from retail_observer import load_hand_detectors
        from visible_hand_space import HandSpace
        self.detectors = load_hand_detectors()
        self.memory = HandSpace()

    def close(self):
        for detector in self.detectors:
            detector.close()

    def observe(self, data):
        visible = np.zeros(len(RAYS),bool)
        boxes = []
        summary = {}
        blocked = False
        frames = []
        reasons = set()
        unlocated = False
        for view,detector in zip(('chest','left'),self.detectors):
            mm = data[view+'_mm']
            k = data[view+'_K']
            pose = data['base_from_'+view]
            rgb = data[view+'_rgb']
            if (mm.shape!=rgb.shape[:2] or mm.dtype!=np.uint16 or pose.shape!=(4,4)
                    or k.shape!=(3,3) or not np.isfinite(pose).all() or not np.isfinite(k).all()
                    or min(k[0,0],k[1,1])<=0):
                raise ValueError('invalid registered RGB-D')
            detections = detector.infer_rgb(rgb)
            masks = [hit.mask for hit in detections]
            fresh_masks = [hit.mask for hit in detections if not hit.is_prediction]
            if np.mean((mm>150)&(mm<1800)) < .15:
                raise ValueError('insufficient workspace depth in '+view)
            if any(mask is None or mask.shape!=mm.shape for mask in masks):
                raise ValueError('missing semantic hand mask')
            if any(np.count_nonzero(mask & (mm>150) & (mm<1800))<4 for mask in fresh_masks):
                unlocated = True
                reasons.add('unlocated_hand')
            frames.append((view,rgb,mm,k,pose,masks,fresh_masks))
            summary[view] = dict(mask_count=len(masks), fresh=len(fresh_masks))
            if masks:
                reasons.add(view+'_hand')
            inside, seen = monitor_opening(mm,k,pose)
            visible |= seen
            if len(inside)>=4:
                blocked = True
                boxes.extend((inside.min(axis=0),inside.max(axis=0)))
                reasons.add(view+'_occupied_entry')
        remembered,bounds,count = self.memory.update(frames)
        if remembered:
            blocked = True
            if count:
                reasons.add('hand_volume_not_yet_clear')
                boxes.extend(bounds)
        summary['unresolved_3d_cells'] = count
        # Missing depth toward the opening, even with no semantic hand, holds.
        if not visible.all():
            blocked = True
            reasons.add('opening_occluded')
        bounds = [np.min(boxes,axis=0).tolist(),np.max(boxes,axis=0).tolist()] if boxes else None
        return dict(blocked=blocked,unlocated=unlocated,bounds=bounds,causes=sorted(reasons),
                    residual_boxes=self.memory.obstacle_boxes(),
                    visible_rays=int(visible.sum()),total_rays=len(visible),views=summary)


class Watch:
    def __init__(self, directory, hz, *, allow_residual_plan=False):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True,exist_ok=True)
        self.stream = uuid4().hex
        self.hz = hz
        self.next_tick = 0
        self.last_tick = None
        self.clear_since = None
        self.bounds = None
        self.unlocated = False
        self.samples = 0
        self.clear = False
        self.events = []
        self.max_wall_latency = 0.
        self.reason = []
        self.allow_residual_plan = allow_residual_plan
        self.residual_since = None
        self.residual_boxes = set()
        self.checked_boxes = frozenset()

    def can_plan_around_unknown(self):
        return bool(self.allow_residual_plan and not self.unlocated and self.residual_boxes
                    and self.residual_since is not None and self.last_tick is not None
                    and self.last_tick-self.residual_since >= .65*self.hz)

    def checked_carry(self, phase):
        return (phase == "carry" and self.can_plan_around_unknown()
                and self.residual_boxes.issubset(self.checked_boxes))

    def poll(self, tick, phase, camera):
        if self.last_tick is not None and tick < self.last_tick:
            raise ValueError('nonmonotonic simulation clock')
        if self.last_tick is not None and tick-self.last_tick > self.hz*.25:
            self.clear_since = None
            self.clear = False
            self.residual_since = None
            self.checked_boxes = frozenset()
        if tick < self.next_tick:
            return self.clear
        before = time.monotonic()
        try:
            result = self.frame_result(tick,camera,before)
        except (OSError, ValueError, RuntimeError) as exc:
            result = dict(blocked=True, unlocated=False, bounds=None, visible_rays=0, causes=[str(exc)])
        previous = self.clear
        self.last_tick = tick
        self.next_tick = tick+max(1,self.hz//8)
        self.samples += 1
        latency = time.monotonic()-before
        self.max_wall_latency = max(self.max_wall_latency,latency)
        self.reason = result['causes']
        boxes = result.get("residual_boxes",[])
        residual_only = (self.allow_residual_plan and result['blocked'] and self.reason == ["hand_volume_not_yet_clear"]
                         and not result["unlocated"] and 0 < len(boxes) <= 180
                         and 0 < result["visible_rays"] == result.get("total_rays", -1))
        if residual_only:
            current = {tuple(np.asarray(box).ravel().tolist()) for box in boxes}
            if self.residual_since is None or not current.issubset(self.residual_boxes):
                self.residual_since = tick
                self.checked_boxes = frozenset()
            self.residual_boxes = current
        else:
            self.residual_since = None
            self.residual_boxes = set()
            self.checked_boxes = frozenset()
        if result['blocked']:
            self.clear_since = None
            self.unlocated |= result['unlocated']
            if result['bounds'] is not None:
                bounds = np.asarray(result['bounds'])
                self.bounds = bounds if self.bounds is None else np.array([
                    np.minimum(self.bounds[0],bounds[0]),np.maximum(self.bounds[1],bounds[1])])
        elif self.clear_since is None:
            self.clear_since = tick
        self.clear = (self.clear_since is not None and (tick-self.clear_since)/self.hz >= .65
                      and not self.unlocated)
        if self.clear != previous or self.samples==1:
            event = dict(tick=tick,phase=phase,clear=self.clear,causes=self.reason,
                         visible_rays=result['visible_rays'],unlocated=self.unlocated)
            self.events.append(event)
            with (self.directory/(self.stream+'.watch.jsonl')).open('a') as record:
                record.write(json.dumps(event)+'\n')
        return self.clear

    def frame_result(self,tick,camera,before):
        sample = camera()
        if sample['tick'] != tick:
            raise RuntimeError('stale camera pair')
        number = f'{self.stream}-{tick}'
        request = self.directory/(number+'.images')
        response = request.with_suffix('.detection')
        data = {'stream': self.stream, 'tick': tick}
        for name in ('chest','left'):
            data[name+'_rgb'] = sample[name+'_rgb']
            data[name+'_mm'] = np.rint(np.clip(sample[name+'_depth_m'],0.,5.)*1000).astype('u2')
            for key in (name+'_K','base_from_'+name):
                data[key] = sample[key]
        with request.with_suffix('.writing').open('wb') as f:
            np.savez(f,**data)
        os.replace(request.with_suffix('.writing'),request)
        try:
            deadline = before+4.
            while not response.exists() and time.monotonic()<deadline:
                time.sleep(.005)
            if response.exists():
                result = json.loads(response.read_text())
            else:
                result = {'error':'RGB-D observer timed out'}
        except (OSError,ValueError) as exc:
            result = {'error':str(exc)}
        finally:
            request.unlink(missing_ok=True)
            response.unlink(missing_ok=True)
        if 'error' in result or result.get('tick')!=tick or result.get('stream')!=self.stream:
            raise ValueError(result.get('error','observer frame mismatch'))
        return result

    def report(self):
        return dict(samples=self.samples, events=self.events, max_render_and_observer_wall_s=self.max_wall_latency,
                    last_causes=self.reason, last_bounds=None if self.bounds is None else self.bounds.tolist())


def serve(directory):
    vision = None
    stream = None
    try:
        vision = Vision()
        (directory/'watch-ready').touch()
        while True:
            for request in sorted(directory.glob('*.images')):
                reply = request.with_suffix('.detection')
                if reply.exists():
                    continue
                try:
                    with np.load(request,allow_pickle=False) as data:
                        incoming = str(data['stream'])
                        if stream is not None and incoming != stream:
                            vision.close()
                            vision = Vision()
                        stream = incoming
                        tick = int(data['tick'])
                        result = dict(stream=stream,tick=tick,**vision.observe(data))
                        if os.environ.get("OPENARM_GUARD_DIAGNOSTICS"):
                            if result['blocked'] or tick%120<15:
                                with (directory/(stream+'.diagnostics.jsonl')).open('a') as log:
                                    log.write(json.dumps(result)+'\n')
                            # Preserving the moving visitor and preceding background makes the
                            # hold reproducible offline with the exact same optical inputs.
                            if tick < 3200:
                                folder = directory/'observation-replay'
                                folder.mkdir(exist_ok=True)
                                with (folder/f"{stream}-{tick:07}.npz").open('wb') as trace:
                                    np.savez_compressed(trace,**{k:data[k] for k in data.files})
                except (ValueError, RuntimeError, KeyError, OSError) as exc:
                    result = dict(error=str(exc))
                if request.exists():
                    publish(reply,result)
            time.sleep(.004)
    finally:
        if vision is not None:
            vision.close()


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory',type=Path)
    serve(parser.parse_args().directory)
