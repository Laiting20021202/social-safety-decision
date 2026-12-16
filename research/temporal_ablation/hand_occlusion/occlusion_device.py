"""Isaac-only line-of-sight intervention. An opaque USD card has no collision body."""
import numpy as np
from pxr import UsdGeom, Gf


class DisplayCard:
    def __init__(self, stage, mode, out):
        assert mode in ("late", "early", "partial", "clear", "chest")
        self.mode=mode
        self.out=out/'audit-depth'
        self.out.mkdir()
        self.card=UsdGeom.Cube.Define(stage,"/World/OpaqueDisplayCard")
        self.card.CreateSizeAttr(1.)
        self.card.CreateDisplayColorAttr([(.44,.225,.075)])
        self.shift=self.card.AddTranslateOp()
        self.size=np.array([.12,.43,.004])
        if mode=="chest":
            self.size[1]=.18
        self.card.AddScaleOp().Set(Gf.Vec3f(*self.size.tolist()))
        self.card.MakeInvisible()

    def move(self,t):
        # A single world-frame panel traverses both lines of sight.
        first,last=(.02,1.40) if self.mode=="early" else (.75,1.68)
        if self.mode=="clear" or t<first or t>=last+.43:
            self.card.MakeInvisible()
            return None
        u=np.clip(min((t-first)/.43,1+(last-t)/.43),0,1)
        target=.253 if self.mode=="partial" else .190
        center=np.array([.425+(target-.425)*u*u*(3-2*u),
                         -.042 if self.mode=="chest" else .042, .398])
        self.shift.Set(Gf.Vec3d(*center.tolist()))
        self.card.MakeVisible()
        return [list(center-self.size/2),list(center+self.size/2)]

    def measure(self,row,views,secondary,bounds,t):
        row.update(panel_bounds_m=bounds,sim_elapsed_s=t,
                   optical_poses=[cam.transform.tolist() for cam in views],
                   intrinsics=[cam.k.tolist() for cam in views])
        if secondary is not None and secondary.start is not None:
            v=secondary.hand_vertices
            row.update(other_hand_vertices_m=v.round(6).tolist(),
                       other_visible_pixels=[cam.visible_pixels(v) for cam in views])
        # Camera-native optical depth at projected hand vertices only, outside ROS.
        for key in ('hand_vertices_m','other_hand_vertices_m'):
            if key not in row:
                continue
            v=np.array(row[key])
            out=[]
            for cam in views:
                xyz=(v-cam.transform[:3,3])@cam.transform[:3,:3]
                uv=np.rint(xyz[:,:2]/np.maximum(xyz[:,2:],1e-8)*cam.k.diagonal()[:2]+[320,180]).astype(int)
                valid=(xyz[:,2]>.015)&(uv>=0).all(1)&(uv<[640,360]).all(1)
                depths=np.zeros(len(v),np.uint16)
                x,y=uv[valid].T
                z=cam.cam.get_depth()[y,x]
                depths[valid]=np.where(np.isfinite(z)&(z>0)&(z<6),np.rint(1000*z),0).astype(np.uint16)
                out.append(depths)
            np.save(self.out/f"{row['stamp_ns']}-{key}.npy",np.stack(out))
