"""Pose the complete Drive Sheila mesh, including her own skinned hand."""

from pathlib import Path

import numpy as np
from pxr import Gf, Usd, UsdGeom, UsdPhysics, UsdSkel, Vt
from scipy.spatial.transform import Rotation

from sim3d.visitor import APPROACH_S, reach_pose
from sim3d.x9_skin import normals, surface


def unit(v):
    return v / max(1.e-10, np.linalg.norm(v))


def align(a, b):
    a, b = unit(a), unit(b)
    return Rotation.from_quat(np.r_[np.cross(a, b), 1. + a @ b]).as_matrix()


class Shopper:
    def __init__(self, trial, hz, output, experiment=None):
        self.start, self.hz = None, hz
        self.experiment = experiment
        self.hand_speed = experiment["hand_speed_scale"] if experiment else 1.
        self.approach_duration = APPROACH_S / self.hand_speed
        self.reflected = bool(experiment and experiment["side"] == "right")
        stage = trial.world.stage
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
        paths = [str(path) for path in query.GetJointOrder()]
        names = [path.split("/")[-1] for path in paths]
        arm = [names.index(name) for name in ("R_Upperarm", "R_Forearm", "R_Hand")]
        turn = Rotation.from_euler("z", -84., degrees=True)
        xyz, joints = turn.apply(np.asarray(points)*.01), turn.apply(joints)
        ground = UsdGeom.Xformable(stage.GetPrimAtPath("/World/Store")).ComputeLocalToWorldTransform(0)[3][2]
        shift = np.array([-.047, .402, ground]) - np.r_[joints[arm[0], :2], xyz[:, 2].min()]
        self.vertices = xyz + shift
        self.lean = np.clip((xyz[:, 2:3]-.24)/.56, 0., 1.)
        self.shoulder, self.elbow, self.wrist = joints[arm] + shift
        indices, values = weights.ComputeJointInfluences()
        indices = np.asarray(indices).reshape(len(xyz), -1)
        values = np.asarray(values).reshape(indices.shape)

        def influence(joint):
            mask = np.array([p == paths[joint] or p.startswith(paths[joint]+"/") for p in paths])
            return (mask[indices] * values).sum(1)

        hand = influence(arm[2])
        self.lower = influence(arm[1])[:, None]
        self.upper = influence(arm[0])[:, None] - self.lower
        self.faces = np.asarray(skin.GetFaceVertexIndicesAttr().Get()).reshape(-1, 3)
        if self.reflected:
            self.faces = self.faces[:, ::-1].copy()
        self.mesh = UsdGeom.Mesh.Define(stage, "/World/Shopper")
        self.mesh.CreateFaceVertexCountsAttr(skin.GetFaceVertexCountsAttr().Get())
        self.mesh.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(self.faces.astype("i4").ravel()))
        if experiment:
            ids = np.full(len(xyz), -1, dtype=int)
            selected = hand >= .5
            ids[selected] = np.arange(selected.sum())
            triangles = ids[self.faces]
            np.save(output / "hand-triangles.npy", triangles[np.all(triangles >= 0, axis=1)])
        self.mesh.CreateNormalsAttr()
        # Color by garment and body joints when no source texture accompanies the USD.
        colors = np.tile([.027, .043, .073], (len(xyz), 1))
        colors[influence(names.index("Spine01")) > .18] = [.028, .113, .138]
        head = influence(names.index("Head")) > .3
        colors[head | (hand > .36) | (influence(names.index("L_Hand")) > .36)] = [.50, .242, .147]
        colors[head & (xyz[:, 2] > joints[names.index("Head"), 2]+.055)] = [.039, .018, .009]
        colors[xyz[:, 2] < xyz[:, 2].min()+.08] = [.16, .15, .14]

        # Express the authored phalanges in the palm frame. Every vertex retains
        # its original joint weights. Only the desired reach and finger curl change.
        local = {name: p+shift-self.wrist for name, p in zip(names, joints)}
        y = -unit(local["R_Mid1"])
        z = unit(np.cross(local["R_Index1"] - local["R_Pinky1"], y))
        basis = np.column_stack([np.cross(y, z), y, z])
        self.mask = hand > .001
        self.palm = (self.vertices[self.mask] - self.wrist) @ basis
        self.blend = hand[self.mask, None]
        self.digits = []
        for digit, spread in (("Thumb", .76), ("Index", .155), ("Mid", .018), ("Ring", -.09), ("Pinky", -.20)):
            bones = ["R_" + digit + str(i) for i in (1, 2, 3)]
            pivots = np.array([local[b] @ basis for b in bones])
            # The last segment continues from the fingertip joint to the mesh tip.
            pivots = np.vstack([pivots, pivots[-1]+.018*unit(pivots[-1]-pivots[-2])])
            weight = np.array([(values * (indices == names.index(b))).sum(1)[self.mask] for b in bones])
            self.digits.append((digit, spread, pivots, weight))
        # The animation archive references an external texture that may be
        # absent. Shade the actual hand vertices across the palm and joints.
        palm = self.palm
        rim = np.clip((palm[:, 1] - .002)/.012, 0., 1.)[:, None]
        skin_tone = np.tile([.56, .294, .183], (len(palm), 1))
        for _, _, pivots, _ in self.digits:
            distance = np.linalg.norm(palm[:, None] - pivots[None, :3], axis=2).min(axis=1)
            skin_tone += np.exp(-(distance[:, None]/.015)**2) * [.065, -.008, -.004]
            tip = pivots[2]*.42 + pivots[3]*.58
            nail = np.exp(-np.sum(((palm - tip - [0, 0, .006])/[.005, .008, .004])**2, axis=1))
            skin_tone += nail[:, None] * [.23, .22, .185]
        colors[self.mask] = skin_tone * (1.-rim) + [.019, .066, .083]*rim
        surface(self.mesh, skin, colors, Path("/x9/rp_sheila_rigged_005_dif.jpg"))
        self.guides = []
        for i, radius in enumerate([.043, .033, .031] + [.010, .009, .008]*5):
            link = UsdGeom.Capsule.Define(stage, f"/World/ShopperLink{i:02d}")
            link.CreatePurposeAttr("guide")
            link.CreateAxisAttr("Z")
            link.CreateRadiusAttr(radius)
            link.CreateHeightAttr(.012)
            UsdPhysics.CollisionAPI.Apply(link.GetPrim())
            UsdPhysics.RigidBodyAPI.Apply(link.GetPrim()).CreateKinematicEnabledAttr(True)
            self.guides.append((link, link.AddTranslateOp(), link.AddOrientOp()))
        self.source, self.skin, self.query, self.weights = source, skin, query, weights
        self.turn, self.shift, self.ground = turn, shift, ground
        self.arm = arm
        self.knuckles = [[names.index(f"R_{digit}{i}") for i in (1, 2, 3)]
                         for digit, *_ in self.digits]
        self.rest = self.reach(0., "shelf-reach")

    def fingers(self, flex):
        shape = self.palm.copy()
        bones = [(np.zeros(3), [0., -.092, 0.])]
        for digit, spread, pivots, weight in self.digits:
            start = pivots[0]
            for i, (base, end) in enumerate(zip(pivots, pivots[1:])):
                # Index leads, with a progressively softer curl toward the little finger.
                curl = {"Thumb": .68, "Index": .54, "Mid": .74, "Ring": .92, "Pinky": 1.03}[digit]
                tilt = (.36 if digit == "Thumb" else .09) + i*.14 + flex*curl*(.25+.48*i)
                heading = spread if digit != "Thumb" else (.76, .49, .33)[i]
                target = np.array([np.sin(heading), -np.cos(heading), -np.tan(tilt)])
                rotation = align(end-base, target)
                moved = (self.palm-base) @ rotation.T + start
                shape += (weight[i, :, None]/self.blend) * (moved-self.palm)
                finish = start + rotation @ (end-base)
                bones.append((start, finish))
                start = finish
        return shape, np.asarray(bones)

    def reach(self, t, scenario):
        experiment_outside = self.experiment and scenario == "outside-reach"
        if experiment_outside:
            scenario = "shelf-reach"
        position, angles, flex = reach_pose(t, scenario)
        inspect = np.sin(np.pi*np.clip((t-1.02)/1.39, 0., 1.))**2
        angles += inspect * np.array([-3.5, 5., -4.])
        flex += .045 * inspect
        end_y = -.069 if scenario == "shelf-reach" else .215
        rest = np.clip((position[1]-end_y)/(.59-end_y), 0., 1.)
        # Reach below the observer wrist, then come up in front of the lane.
        position[0] = .252 - .225*rest**2
        position[1] += .120*rest + .039*(1-rest)
        position[2] = .351 - .331*rest**1.6
        angles[0] += 66. * rest**2
        if experiment_outside:
            # Keep the hand visible beside the carry sweep. The right-side
            # approach is reflected after posing, including this offset.
            offset = [-.20, .18, -.12] if self.reflected else [.05, .17, -.02]
            position += np.asarray(offset)*(1-rest)
        # Lean toward the shelf as the palm reaches the same target. This keeps
        # the bent forearm under the stationary observer gripper at full reach.
        lean = np.array([.063-.083*rest, .242*rest, -.050*(1-rest)])
        shoulder = self.shoulder + lean
        orientation = Rotation.from_euler("xyz", angles, degrees=True).as_matrix()
        wrist = position + orientation @ [0., .095, -.002]
        direction = wrist - shoulder
        d = np.linalg.norm(direction)
        direction /= d
        bend = np.array([-.32, 0., -1.])
        bend -= direction * (bend @ direction)
        bend /= np.linalg.norm(bend)
        u = np.linalg.norm(self.elbow - self.shoulder)
        v = np.linalg.norm(self.wrist - self.elbow)
        # Move the torso for the last few millimetres rather than stretching the wrist.
        extra = max(0., d - u - v + .001)*direction
        shoulder += extra
        lean += extra
        d = np.linalg.norm(wrist-shoulder)
        along = (d*d + u*u - v*v) / (2*d)
        elbow = shoulder + along*direction + np.sqrt(max(0., u*u-along*along))*bend
        upper = align(self.elbow-self.shoulder, elbow-shoulder)
        lower = align(self.wrist-self.elbow, wrist-elbow)
        p = self.vertices
        a = (p-self.shoulder) @ upper.T + shoulder
        b = (p-self.elbow) @ lower.T + elbow
        torso = p + self.lean * lean
        deformed = torso + self.upper*(a-torso) + self.lower*(b-torso)
        shape, segments = self.fingers(flex)
        hand = shape @ orientation.T + wrist
        deformed[self.mask] += self.blend * (hand - b[self.mask])
        chain = np.array([(shoulder, elbow), (elbow, wrist), *(segments @ orientation.T + wrist)])
        self.publish_pose(deformed, chain)
        return deformed, chain

    def stand_back(self, seconds):
        """Reverse the Drive clip's crouch, keeping the wrist and fingers collidable."""
        # First blend the resting hand back into the authored pose. Play the
        # original standing motion at its source rate, with the feet grounded.
        u = float(np.clip(seconds / .35, 0., 1.))
        blend = u*u*(3.-2.*u)
        elapsed = max(0., seconds-.35)*self.source.GetTimeCodesPerSecond()
        # The source rotates the wrist sharply from frame 312 to 310. Give
        # that joint interpolation 12 time codes so the hand clears smoothly.
        frame = max(200., 320. - elapsed + np.clip(elapsed-8., 0., 12.)*(10./12.))
        frame = float(frame)
        points = self.skin.GetPointsAttr().Get()
        if not self.weights.ComputeSkinnedPoints(self.query.ComputeSkinningTransforms(frame), points, frame):
            raise ValueError("Cannot evaluate Sheila's standing motion")
        bones = np.asarray(self.query.ComputeJointWorldTransforms(UsdGeom.XformCache(frame)))[:, 3, :3]
        xyz = self.turn.apply(np.asarray(points)*.01)
        joints = self.turn.apply(bones)
        shift = self.shift.copy()
        shift[2] = self.ground - xyz[:, 2].min()

        def place(p):
            lean = np.clip((p[:, 2:3]-.24)/.56, 0., 1.)
            return p + shift + lean * [-.020, .242, 0.]
        joints = place(joints)
        shoulder, elbow, wrist = joints[self.arm]
        chain = [(shoulder, elbow), (elbow, wrist), (wrist, joints[self.knuckles[2][0]])]
        for ids in self.knuckles:
            a, b, c = joints[ids]
            chain.extend([(a, b), (b, c), (c, c+.018*unit(c-b))])
        self.publish_pose((1-blend)*self.rest[0] + blend*place(xyz),
                          (1-blend)*self.rest[1] + blend*np.asarray(chain))
        return frame <= 200.

    def publish_pose(self, deformed, chain):
        if self.reflected:
            deformed, chain = deformed.copy(), np.asarray(chain).copy()
            deformed[:, 1] = -.142 - deformed[:, 1]
            chain[..., 1] = -.142 - chain[..., 1]
        self.hand_vertices = deformed[self.mask][self.blend[:, 0] >= .5]
        self.mesh.GetPointsAttr().Set(Vt.Vec3fArray.FromNumpy(deformed.astype("f4")))
        self.mesh.GetNormalsAttr().Set(normals(deformed, self.faces))
        for (link, translate, orient), (start, end) in zip(self.guides, chain):
            radius = link.GetRadiusAttr().Get()
            link.GetHeightAttr().Set(float(max(.004, np.linalg.norm(end-start)-radius)))
            translate.Set(Gf.Vec3d(*((start+end)/2.)))
            q = Rotation.from_matrix(align(np.array([0., 0., 1.]), end-start)).as_quat()
            orient.Set(Gf.Quatf(float(q[3]), Gf.Vec3f(*q[:3])))

    def natural_reach(self, tick, *, scenario):
        if self.start is None:
            return
        elapsed = (tick-self.start) / self.hz
        # Scale the incoming motion while keeping the inspection and return
        # on the original clock after the hand reaches its target.
        elapsed = min(elapsed * self.hand_speed, APPROACH_S) + max(0., elapsed-self.approach_duration)
        # A shopper inspects the pack for an extra second, then retracts.
        t = elapsed - np.clip((elapsed-APPROACH_S)/2.3, 0., 1.)
        if t < 3.55:
            self.reach(t, scenario)
        elif self.stand_back(t-3.55):
            self.start = None
