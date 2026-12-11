"""Retarget the supplied shopping pose to the articulated hand of the grasp device."""

import numpy as np
from pxr import Gf, Usd, UsdGeom, UsdPhysics, UsdSkel, Vt
from scipy.spatial.transform import Rotation

from sim3d.visitor import Visitor, reach_pose


def align(a, b):
    a = a / np.linalg.norm(a)
    b = b / np.linalg.norm(b)
    return Rotation.from_quat(np.r_[np.cross(a, b), 1. + a @ b]).as_matrix()


class Shopper(Visitor):
    def __init__(self, trial, hz, output):
        super().__init__(trial, hz, output)
        stage = self.stage
        # Only the cuff of the scanned forearm is needed with the full character.
        cuff = UsdGeom.Mesh.Get(stage, "/World/VisitorHand/Sleeve")
        cloth = np.array(cuff.GetPointsAttr().Get())
        cloth[:, 1] = .072 + (cloth[:, 1]-.072)*.20
        cuff.GetPointsAttr().Set(Vt.Vec3fArray.FromNumpy(cloth))
        self.orientation = UsdGeom.Xformable(self.camera_hand.GetAttr().GetPrim()).AddRotateXYZOp()
        source = Usd.Stage.Open("/x9/Sheila_anim.usd")
        root = next(UsdSkel.Root(p) for p in source.Traverse() if p.IsA(UsdSkel.Root))
        skeleton = next(UsdSkel.Skeleton(p) for p in source.Traverse() if p.IsA(UsdSkel.Skeleton))
        skin = next(UsdGeom.Mesh(p) for p in source.Traverse() if p.IsA(UsdGeom.Mesh))
        reach = next(p for p in source.Traverse() if p.GetName() == "Scene_03")
        UsdSkel.BindingAPI.Apply(skeleton.GetPrim()).CreateAnimationSourceRel().SetTargets([reach.GetPath()])
        cache = UsdSkel.Cache()
        cache.Populate(root, Usd.PrimDefaultPredicate)
        query = cache.GetSkelQuery(skeleton)
        weights = cache.GetSkinningQuery(skin.GetPrim())
        frame = 320
        points = skin.GetPointsAttr().Get()
        if not weights.ComputeSkinnedPoints(query.ComputeSkinningTransforms(frame), points, frame):
            raise ValueError("Invalid X9 shopper skin binding")
        joints = np.asarray(query.ComputeJointWorldTransforms(UsdGeom.XformCache(frame)))[:, 3, :3]
        names = [str(path).split("/")[-1] for path in query.GetJointOrder()]
        arm = [names.index(name) for name in ("R_Upperarm", "R_Forearm", "R_Hand")]
        # Scene_03 authors skeleton-space points in cm. Put the soles on the X9 floor.
        xyz = np.asarray(points) * .01
        turn = Rotation.from_euler("z", -84., degrees=True)
        xyz, joints = turn.apply(xyz), turn.apply(joints)
        ground = UsdGeom.Xformable(stage.GetPrimAtPath("/World/Store")).ComputeLocalToWorldTransform(0)[3][2]
        shift = np.array([-.047, .402, ground]) - np.r_[joints[arm[0], :2], xyz[:, 2].min()]
        self.vertices = xyz + shift
        self.lean = np.clip((xyz[:, 2:3]-.24)/.56, 0., 1.)
        self.shoulder, self.elbow, self.wrist = joints[arm] + shift
        indices, values = weights.ComputeJointInfluences()
        indices = np.asarray(indices).reshape(len(xyz), -1)
        values = np.asarray(values).reshape(indices.shape)
        paths = [str(path) for path in query.GetJointOrder()]

        def influence(joint):
            mask = np.array([p == paths[joint] or p.startswith(paths[joint]+"/") for p in paths])
            return (mask[indices] * values).sum(1)

        hand = influence(arm[2])
        self.lower = influence(arm[1])[:, None]
        self.upper = influence(arm[0])[:, None] - self.lower
        faces = np.asarray(skin.GetFaceVertexIndicesAttr().Get()).reshape(-1, 3)
        faces = faces[hand[faces].min(axis=1) < .5]
        self.body = UsdGeom.Mesh.Define(stage, "/World/Shopper")
        self.body.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(faces), 3, np.int32)))
        self.body.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(faces.ravel().copy()))
        self.body.CreateSubdivisionSchemeAttr("none")
        self.body.CreateDoubleSidedAttr(True)
        # The shared animation archive omits the referenced external diffuse and normal maps.
        colors = np.tile([.045, .094, .145], (len(xyz), 1)).astype("f4")
        colors[xyz[:, 2] > .55] = [.37, .152, .073]
        colors[(xyz[:, 2] > .86) | (influence(names.index("L_Hand")) > .4)] = [.59, .34, .21]
        colors[(xyz[:, 2] > .97) | (xyz[:, 2] < .105)] = [.054, .031, .021]
        self.body.CreateDisplayColorPrimvar(UsdGeom.Tokens.vertex).Set(Vt.Vec3fArray.FromNumpy(colors))
        self.links = []
        for label, length, radius in (("Upper", .226, .043), ("Lower", .213, .033)):
            link = UsdGeom.Capsule.Define(stage, "/World/Shopper" + label)
            link.CreatePurposeAttr("guide")
            link.CreateRadiusAttr(radius)
            link.CreateHeightAttr(length - 2*radius)
            UsdPhysics.CollisionAPI.Apply(link.GetPrim())
            UsdPhysics.RigidBodyAPI.Apply(link.GetPrim()).CreateKinematicEnabledAttr(True)
            self.links.append((link.AddTranslateOp(), link.AddOrientOp()))
        self.reach(0., "shelf-reach")

    def reach(self, t, scenario):
        position, angles, flex = reach_pose(t, scenario)
        end_y = -.069 if scenario == "shelf-reach" else .215
        rest = np.clip((position[1]-end_y)/(.59-end_y), 0., 1.)
        # Reach below the observer wrist, then come up in front of the lane.
        position[0] = .277 - .25*rest**2
        position[1] += .120*rest + .039*(1-rest)
        position[2] = .355 - .335*rest**1.6
        angles[0] += 66. * rest**2
        # Lean toward the shelf as the palm reaches the same target. This keeps
        # the bent forearm under the stationary observer gripper at full reach.
        lean = np.array([.032-.052*rest, .242*rest, -.050*(1-rest)])
        shoulder = self.shoulder + lean
        self.orientation.Set(Gf.Vec3f(*map(float, angles)))
        self.pose(position, flex)
        wrist = position + Rotation.from_euler("xyz", angles, degrees=True).apply([0., .112, -.002])
        direction = wrist - shoulder
        d = np.linalg.norm(direction)
        direction /= d
        bend = np.array([-.48, 0., -1.])
        bend -= direction * (bend @ direction)
        bend /= np.linalg.norm(bend)
        u = np.linalg.norm(self.elbow - self.shoulder)
        v = np.linalg.norm(self.wrist - self.elbow)
        along = (d*d + u*u - v*v) / (2*d)
        elbow = shoulder + along*direction + np.sqrt(max(0., u*u-along*along))*bend
        upper = align(self.elbow-self.shoulder, elbow-shoulder)
        lower = align(self.wrist-self.elbow, wrist-elbow)
        p = self.vertices
        a = (p-self.shoulder) @ upper.T + shoulder
        b = (p-self.elbow) @ lower.T + elbow
        torso = p + self.lean * lean
        deformed = torso + self.upper*(a-torso) + self.lower*(b-torso)
        self.body.GetPointsAttr().Set(Vt.Vec3fArray.FromNumpy(deformed.astype("f4")))
        for (translate, orient), (start, end) in zip(self.links, [(shoulder, elbow), (elbow, wrist)]):
            translate.Set(Gf.Vec3d(*((start+end)/2.)))
            q = Rotation.from_matrix(align(np.array([0., 0., 1.]), end-start)).as_quat()
            orient.Set(Gf.Quatf(float(q[3]), Gf.Vec3f(*q[:3])))

    def natural_reach(self, tick, *, scenario):
        if self.start is None:
            return
        elapsed = (tick-self.start) / self.hz
        # A shopper inspects the pack for an extra second, then retracts.
        t = elapsed - np.clip(elapsed-1.65, 0., 1.)
        self.reach(min(t, 3.55), scenario)
        if t >= 3.55:
            self.start = None
