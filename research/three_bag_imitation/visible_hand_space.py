"""Keep possible hand locations until registered RGB-D views explain their disappearance."""
import numpy as np


class HandSpace:
    # Includes the transfer, both approaches and the release shelf. Semantic hits
    # anywhere in either image still hold; the outside volume is not certified.
    lo = np.array([-.04,-.46,.015])
    hi = np.array([.48,.16,.55])
    spacing = .012

    def __init__(self):
        axes = [np.arange(lo,hi+self.spacing,self.spacing) for lo,hi in zip(self.lo,self.hi)]
        self.points = np.stack(np.meshgrid(*axes,indexing='ij'),axis=-1).reshape(-1,3)
        self.occupied = np.zeros(len(self.points),bool)
        self.projection = {}
        self.background = {}

    def obstacle_boxes(self):
        """A bounded conservative cover of unresolved cells, in base metres."""
        indices = np.rint((self.points[self.occupied]-self.lo)/self.spacing).astype(int)
        # Merge only complete contiguous runs of occupied cells. Empty cells
        # inside an aligned cubic bin need no inflation a second time.
        cells = set(map(tuple,indices))
        boxes = []
        for x,y,z in sorted(cells):
            if (x,y,z) not in cells:
                continue
            end_z = z+1
            while end_z-z<3 and (x,y,end_z) in cells:
                end_z += 1
            end_y = y+1
            while end_y-y<3 and all((x,end_y,k) in cells for k in range(z,end_z)):
                end_y += 1
            end_x = x+1
            while end_x-x<3 and all((end_x,j,k) in cells for j in range(y,end_y) for k in range(z,end_z)):
                end_x += 1
            cells.difference_update((i,j,k) for i in range(x,end_x) for j in range(y,end_y) for k in range(z,end_z))
            bounds = self.lo + (np.array([[x,y,z],[end_x,end_y,end_z]])-.5)*self.spacing
            boxes.append(bounds.round(6).tolist())
        return boxes

    def rays(self, name, k, pose, shape):
        key = (k.tobytes(),pose.tobytes(),shape)
        if name in self.projection:
            old,uv = self.projection[name]
            if key != old:
                raise ValueError('camera calibration changed during hold')
            return uv
        optics = (self.points-pose[:3,3]) @ pose[:3,:3]
        proj = optics @ k.T
        u,v = np.rint(proj[:,:2]/proj[:,2:]).astype(int).T
        z = optics[:,2]*1000.
        inside = np.flatnonzero((z>150)&(v>=0)&(v<shape[0])&(u>=0)&(u<shape[1]))
        uv = inside,v[inside],u[inside],z[inside]
        self.projection[name] = key,uv
        return uv

    def update(self, frames):
        possible = np.zeros_like(self.occupied)
        metric_hand = np.zeros_like(self.occupied)
        clear = np.zeros_like(self.occupied)
        current = []
        seen_masks = False
        for name,rgb,mm,k,pose,masks,fresh_masks in frames:
            inside,v,u,z = self.rays(name,k,pose,mm.shape)
            depth = mm[v,u].astype('i4')
            valid = (depth>150)&(depth<1800)
            # Clearance is a positive ray observation beyond a previously possible
            # hand location. Missing depth by itself supplies no clearance.
            free = valid & (depth > z+28.)
            mask = np.logical_or.reduce(masks) if masks else np.zeros(mm.shape,bool)
            seen_masks |= bool(masks)
            changed = np.ones(len(depth),bool)
            if name in self.background:
                prior_rgb,prior_mm = self.background[name]
                reference = prior_mm[v,u].astype('i4')
                matches = valid & (reference>150)&(reference<1800)&(np.abs(depth-reference)<6)
                matches &= np.max(abs(rgb[v,u].astype('i2')-prior_rgb[v,u]),axis=1)<14
                # Remove padded mask pixels lying on a positively measured and
                # visually recovered background. During a detection the robot is held.
                changed = ~matches
                free |= matches & (depth >= z-15.) & ~mask[v,u]
            clear[inside] |= free
            # Optical-flow extrapolations hold the robot but cannot turn a newly
            # covered pixel into a new positive depth observation of the hand.
            for fresh in fresh_masks:
                masked = fresh[v,u] & changed
                observed = masked & valid & (np.abs(depth-z)<=22.)
                metric_hand[inside] |= observed
                possible[inside] |= observed | (masked & ~valid)
            current.append((name,rgb,mm))
        # Two-view empty-space evidence can disambiguate one camera's missing depth.
        self.occupied = metric_hand | ((self.occupied | possible) & ~clear)
        active = self.points[self.occupied]
        if not seen_masks and not len(active):
            self.background = {n:(im.copy(),depth.copy()) for n,im,depth in current}
        if len(active):
            bounds = [active.min(axis=0)-self.spacing,active.max(axis=0)+self.spacing]
        else:
            bounds = None
        return bool(seen_masks or len(active)),bounds,int(len(active))
