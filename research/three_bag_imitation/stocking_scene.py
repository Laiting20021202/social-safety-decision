"""Collision-check learned carrying paths with the V10 model, payload and workstation."""
import json
from pathlib import Path
import time
import xml.etree.ElementTree as ET

import numpy as np
import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Pose
from moveit_msgs.msg import AttachedCollisionObject, CollisionObject, Constraints, JointConstraint, RobotState
from moveit_msgs.srv import ApplyPlanningScene, GetMotionPlan, GetStateValidity
from scipy.spatial.transform import Rotation
from sensor_msgs.msg import JointState
from shape_msgs.msg import SolidPrimitive

from stocking_planner import publish
from pouch_envelope import measured_sections

BASE = 'openarm_body_link0'
TIP = 'openarm_right_fingertip_center'
RIGHT = [f'openarm_right_joint{i}' for i in range(1, 8)]
LEFT = [f'openarm_left_joint{i}' for i in range(1, 8)]
FINGERS = ['openarm_right_finger_joint1', 'openarm_left_finger_joint1']
TOUCH = ['openarm_right_' + suffix for suffix in ('hand', 'right_finger', 'left_finger', 'fingertip_center')]
NAMES = RIGHT + LEFT + FINGERS


def collision_box(name, center, size, frame=BASE, rotation=(0.,0.,0.,1.)):
    obj = CollisionObject(id=name, operation=CollisionObject.ADD)
    obj.header.frame_id = frame
    pose = Pose()
    pose.position.x, pose.position.y, pose.position.z = map(float, center)
    pose.orientation.x, pose.orientation.y, pose.orientation.z, pose.orientation.w = map(float, rotation)
    obj.primitives = [SolidPrimitive(type=SolidPrimitive.BOX, dimensions=list(map(float, size)))]
    obj.primitive_poses = [pose]
    return obj


def vector(value, shape):
    a = np.asarray(value, dtype=float)
    if a.shape != shape or not np.isfinite(a).all():
        raise ValueError('invalid or unavailable planning input')
    return a


class Planner(Node):
    def __init__(self, directory):
        super().__init__('stocking_research_planner')
        self.directory = directory
        self.apply = self.create_client(ApplyPlanningScene, '/apply_planning_scene')
        self.check = self.create_client(GetStateValidity, '/check_state_validity')
        self.ompl = self.create_client(GetMotionPlan, '/plan_kinematic_path')
        self.fixture = json.loads(Path('/fixture.json').read_text())
        root = ET.parse('/site.urdf')
        self.limits = np.array([[float(root.find(f"joint[@name='{n}']/limit").get(k))
                                 for k in ('lower', 'upper')] for n in NAMES])
        self.previous = set()
        self.contact_details = []

    def call(self, service, request):
        future = service.call_async(request)
        rclpy.spin_until_future_complete(self, future, timeout_sec=5.)
        if not future.done() or future.result() is None:
            raise RuntimeError('MoveIt service unavailable')
        return future.result()

    def scene(self, req):
        deck, board = (self.fixture[k] for k in ('deck_z_m', 'board_x_m'))
        x, y = self.fixture['pickup_center_m'][:2]
        y += .026
        items = [collision_box('work_base', [0,0,-.235], [.16,.15,.47]),
                 collision_box('floor', [0,0,-.49], [2,2,.04]),
                 collision_box('desk', [.04,y-.035,.026], [.23,.35,.03]),
                 collision_box('feed_edge', [x+.015,y,.059], [.009,.17,.036]),
                 collision_box('deck', [board-.102,-.13,deck-.02], [.204,.30,.04]),
                 collision_box('board', [board+.009,-.13,deck+.13], [.018,.33,.26])]
        if req['packet'] not in (1,2,3):
            raise ValueError('invalid stocking slot')
        if req['packet'] > 1:
            width = .040 + .026*(req['packet']-2)
            items.append(collision_box('previous_pouches',[board-width/2,-.135,deck+.092],[width,.15,.184]))
        # Keep the human envelope at least as large when the registered thin
        # film replaces the legacy rectangular payload model.
        hand_dilation = .12 if req.get("measured_film") else .10
        if req.get('measured_film'):
            # Cover the largest removed cuboid corner in every human bound.
            # sqrt(2)-1 times the largest (9 mm) pose allowance is <4 mm.
            hand_dilation += .008
            if req.get('full_welds') or req.get('lateral_welds') or req.get('recent_welds'):
                hand_dilation += .006
        if req['last_hand_bounds'] is not None:
            lo, hi = vector(req['last_hand_bounds'], (2,3))
            if np.any(hi < lo):
                raise ValueError('invalid hand bounds')
            items.append(collision_box('withdrawn_hand',(lo+hi)/2,hi-lo+hand_dilation))
        boxes = req.get('unresolved_boxes',[])
        if len(boxes) > 180:
            raise ValueError('unbounded hand space')
        if boxes:
            obstacles = CollisionObject(id='unresolved_hand_space',operation=CollisionObject.ADD)
            obstacles.header.frame_id = BASE
            for box in boxes:
                lo,hi = vector(box,(6,)).reshape(2,3)
                if np.any(hi<=lo) or np.any(hi-lo>.040):
                    raise ValueError('invalid unresolved hand cell bounds')
                shape = collision_box('block',(lo+hi)/2,hi-lo+hand_dilation)
                obstacles.primitives.extend(shape.primitives)
                obstacles.primitive_poses.extend(shape.primitive_poses)
            items.append(obstacles)
        tip = vector(req['tool_from_bag'], (4,4))
        rot = tip[:3,:3]
        if (not np.allclose(tip[3], [0,0,0,1]) or not np.allclose(rot.T@rot, np.eye(3), atol=1e-5)
                or not np.isclose(np.linalg.det(rot),1.,atol=1e-5)):
            raise ValueError('invalid measured payload pose')
        quat = Rotation.from_matrix(rot).as_quat()
        size = [.14,.24,.27] if req.get('uncertain_payload') else [.040,.15,.20]
        if req.get('measured_film') and not req.get('uncertain_payload'):
            sections = iter(measured_sections(req.get('full_welds') or req.get('lateral_welds'), req.get('recent_welds')))
            obj = collision_box('carried_pouch',tip[:3,3],next(sections),TIP,quat)
            for size in sections:
                section = collision_box('film_section',tip[:3,3],size,TIP,quat)
                obj.primitives.extend(section.primitives)
                obj.primitive_poses.extend(section.primitive_poses)
        else:
            obj = collision_box('carried_pouch',tip[:3,3],size,TIP,quat)
        self.payload = [] if req.get('empty_grip') else [AttachedCollisionObject(link_name=TIP, touch_links=TOUCH,object=obj)]
        change = ApplyPlanningScene.Request()
        change.scene.is_diff = True
        change.scene.robot_state.is_diff = True
        current = {item.id for item in items}
        items.extend(CollisionObject(id=k,operation=CollisionObject.REMOVE) for k in self.previous-current)
        change.scene.world.collision_objects = items
        if not self.call(self.apply, change).success:
            raise RuntimeError('scene update failed')
        self.previous = current

    def state(self, q):
        return RobotState(joint_state=JointState(name=NAMES,position=[*map(float,q),*self.other]),
                          is_diff=False,attached_collision_objects=self.payload)

    def valid(self, q, group='right_arm'):
        positions = np.r_[q,self.other]
        if np.any(positions < self.limits[:,0]) or np.any(positions > self.limits[:,1]):
            self.contact = 'joint bounds'
            return False
        # A persistent collision of the static base with its mounting pedestal
        # is outside the moving group. Use right_arm including its descendants.
        query = GetStateValidity.Request(group_name=group, robot_state=self.state(q))
        result = self.call(self.check, query)
        self.samples += 1
        if self.samples % 32 == 0:
            self.active_request.with_suffix('.progress').touch()
        if not result.valid:
            self.contact = ','.join(f'{c.contact_body_1}/{c.contact_body_2}' for c in result.contacts)
            self.contact_details = [dict(bodies=[c.contact_body_1,c.contact_body_2],depth_m=c.depth,
                                         point_m=[c.position.x,c.position.y,c.position.z]) for c in result.contacts]
        return result.valid

    def validate_path(self, path):
        if not self.valid(path[0]):
            return False
        for a,b in zip(path,path[1:]):
            count = max(1, int(np.ceil(np.sum(abs(b-a))/.015)))
            for k in range(1,count+1):
                if not self.valid(a+(b-a)*(k/count)):
                    return False
        return True

    def alternate(self, start, goal):
        query = GetMotionPlan.Request()
        motion = query.motion_plan_request
        motion.group_name = 'right_arm'
        motion.pipeline_id = 'ompl'
        motion.planner_id = 'RRTConnect'
        motion.start_state = self.state(start)
        motion.allowed_planning_time = 1.5
        motion.num_planning_attempts = 2
        motion.max_velocity_scaling_factor = .2
        motion.max_acceleration_scaling_factor = .2
        motion.goal_constraints = [Constraints(joint_constraints=[
            JointConstraint(joint_name=name,position=float(q),tolerance_above=.0003,
                            tolerance_below=.0003,weight=1.) for name,q in zip(RIGHT,goal)])]
        result = self.call(self.ompl,query).motion_plan_response
        if result.error_code.val != 1:
            raise RuntimeError('OMPL rejected path, last collision '+self.contact)
        trajectory = result.trajectory.joint_trajectory
        order = [trajectory.joint_names.index(n) for n in RIGHT]
        path = np.asarray([np.asarray(p.positions)[order] for p in trajectory.points])
        if (len(path) < 2 or not np.isfinite(path).all() or max(abs(path[0]-start))>.001 or
                max(abs(path[-1]-goal))>.001):
            raise ValueError('OMPL returned different endpoints')
        path[0], path[-1] = start, goal
        if not self.validate_path(path):
            raise ValueError('OMPL interpolated path obstructed: '+self.contact)
        return path

    def smooth_detour(self, path):
        """Try small endpoint-preserving bends around localized occupied cells."""
        arc = np.r_[0., np.cumsum(np.linalg.norm(np.diff(path,axis=0),axis=1))]
        if arc[-1] < .01:
            return None
        phase = arc/arc[-1]
        for amplitude in (.08,-.08,.16,-.16,.24,-.24):
            for axis in (2,0,1):
                for finish in (.60,1.0):
                    bend = np.sin(np.pi*np.minimum(phase/finish,1.))**2
                    proposal = path.copy()
                    proposal[:,axis] += amplitude*bend
                    if self.validate_path(proposal):
                        return proposal
        return None

    def plan(self, req):
        self.scene(req)
        start = vector(req['start'],(7,))
        self.other = list(map(float,vector([*req['left'], req['finger'], req['left_finger']],(9,))))
        knots = np.asarray(req['knots'],dtype=float)
        if knots.ndim != 2 or knots.shape[1] != 7 or not 1 <= len(knots) <= 256 or not np.isfinite(knots).all():
            raise ValueError('invalid policy knots')
        self.samples, self.contact, self.contact_details = 0, '', []
        discarded = []
        if (req['last_hand_bounds'] is not None or req.get('unresolved_boxes')) and not self.valid(start, 'left_arm'):
            raise ValueError('obstructed stationary arm: '+self.contact)
        path = np.vstack((start,knots))
        if self.validate_path(path):
            method = 'verified_policy'
        else:
            if not self.valid(start) or not self.valid(knots[-1]):
                publish(self.directory/'last-blocked.json',dict(request=req,contacts=self.contact_details))
                raise ValueError('obstructed planning endpoint: '+self.contact)
            # OMPL's own discretization may accept an edge that the denser
            # payload check rejects. Try independent plans with the same scene.
            smooth_path = self.smooth_detour(path) if req.get('unresolved_boxes') else None
            if smooth_path is not None:
                return dict(accepted=True,method='verified_smooth_detour',samples=self.samples,
                            discarded_plans=discarded,path=smooth_path.tolist())
            for _ in range(3):
                try:
                    path = self.alternate(start,knots[-1])
                    break
                except (RuntimeError, ValueError) as exc:
                    discarded.append(str(exc))
            else:
                raise ValueError('no validated detour: '+discarded[-1])
            method = 'ompl_replan'
        return dict(accepted=True,method=method,samples=self.samples,discarded_plans=discarded,path=path.tolist())

    def serve(self):
        for service in [self.apply,self.check,self.ompl]:
            if not service.wait_for_service(timeout_sec=15.):
                raise RuntimeError('MoveIt service missing')
        (self.directory/'ready').touch()
        while rclpy.ok():
            for path in sorted(self.directory.glob('*.request')):
                reply = path.with_suffix('.reply')
                if reply.exists():
                    continue
                self.active_request = path
                try:
                    result = self.plan(json.loads(path.read_text()))
                except (ValueError, RuntimeError, KeyError, TypeError) as exc:
                    result = dict(accepted=False,reason=str(exc))
                if path.exists():
                    publish(reply,result)
                path.with_suffix('.progress').unlink(missing_ok=True)
            time.sleep(.01)


if __name__ == '__main__':
    rclpy.init()
    planner = Planner(Path('/channel'))
    try:
        planner.serve()
    finally:
        planner.destroy_node()
        rclpy.try_shutdown()
