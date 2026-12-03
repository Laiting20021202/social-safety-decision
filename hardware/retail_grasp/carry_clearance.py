"""Check a proposed transfer against site collision meshes, the pouch and the fixture."""
from itertools import combinations
from xml.etree import ElementTree as ET

import numpy as np

from kinematics import transform
from route import JOINTS, LEFT_FINGER, SHELF


class TransferClearance:
    def __init__(self, xml, route):
        import fcl
        import trimesh
        from ament_index_python.packages import get_package_share_directory
        from pathlib import Path
        from kinematics import Model
        self.fcl = fcl
        self.model = Model(xml)
        root = ET.fromstring(xml)
        directory = Path(get_package_share_directory('openarm_description'))
        # The 15-axis recorded path omits the left gripper. Enclose its full
        # prismatic stroke when checking clearance to the unused arm.
        left_sweeps = {}
        for joint in root.findall('joint'):
            if joint.get('type') == 'prismatic' and joint.get('name').startswith('openarm_left_'):
                axis = np.fromstring(joint.find('axis').get('xyz'), sep=' ')
                limit = joint.find('limit')
                left_sweeps[joint.find('child').get('link')] = [
                    axis * float(limit.get(end)) for end in ('lower', 'upper')]
        self.links = {}
        for link in root.findall('link'):
            for col in link.findall('collision'):
                mesh = col.find('geometry/mesh')
                if mesh is None or not mesh.get('filename','').startswith('package://openarm_description/'):
                    raise ValueError('unrecognized OpenArm collision geometry')
                shape = trimesh.load_mesh(directory / mesh.get('filename').split('/',3)[-1])
                shape.apply_scale(np.fromstring(mesh.get('scale','1 1 1'),sep=' '))
                shape.apply_transform(transform(col.find('origin')))
                sweep = left_sweeps.get(link.get('name'))
                if sweep is not None:
                    vertices = np.vstack([shape.vertices + offset for offset in sweep])
                    hull = trimesh.convex.convex_hull(vertices)
                else:
                    hull = shape.convex_hull
                geom = fcl.Convex(hull.vertices, len(hull.faces),
                                  np.column_stack((np.full(len(hull.faces),3),hull.faces)).ravel())
                self.links.setdefault(link.get('name'), []).append(fcl.CollisionObject(geom))
        # Treat rigidly joined links as one body, and the two bodies of a joint
        # as adjacent. Keep every other right-arm/body/left-arm pair.
        home_frames = self.model.frames(dict.fromkeys((*JOINTS, LEFT_FINGER), 0.))
        self.base_from_world = np.linalg.inv(home_frames[route['frame']])
        parent = {key:key for key in home_frames}
        def group(a):
            while parent[a] != a:
                a = parent[a]
            return a
        joints = [(j.find('parent').get('link'),j.find('child').get('link'),j.get('type')) for j in root.findall('joint')]
        for a,b,j in joints:
            if j == 'fixed':
                parent[group(b)] = group(a)
        adjacent = {frozenset((group(a),group(b))) for a,b,_ in joints}
        # Same V10 wrist housing and opposed finger pairs as the site's Isaac
        # self-collision filter (isaac_scene._apply_srdf_collision_filters).
        for side in ('left','right'):
            prefix = 'openarm_'+side+'_'
            adjacent.add(frozenset((group(prefix+'link5'),group(prefix+'link7'))))
            adjacent.add(frozenset((group(prefix+'left_finger'),group(prefix+'right_finger'))))
        self.active = [n for n in self.links if n.startswith('openarm_right_') and n!='openarm_right_link0']
        self.pairs = [(a,b) for a,b in combinations(self.links,2) if (a in self.active or b in self.active)
                      and group(a) != group(b) and frozenset((group(a),group(b))) not in adjacent]
        self.fixture = []
        def box(center,size):
            return fcl.CollisionObject(fcl.Box(*size), fcl.Transform(np.eye(3), np.asarray(center)))
        self.box = box
        deck, board = (route['fixture'][k] for k in ('deck_z_m','board_x_m'))
        feed = route['packets'][0]['feed_center_m']
        self.fixture.extend((box([.04,feed[1]-.035,.026],[.23,.35,.03]),
                             box([feed[0]+.015,feed[1],.059],[.009,.17,.036]),
                             box([board-.102,-.13,deck-.02],[.204,.30,.04]),
                             box([board+.009,-.13,deck+.13],[.018,.33,.26]),
                             box([0.,0.,-.235],[.16,.15,.47])))
        self.request = fcl.DistanceRequest()
        self.route = route

    def verified(self, path, packet_no, bounds, poll):
        """Sample the actual time-scaled spline with a conservative between-sample margin."""
        fcl = self.fcl
        held = self.route['packets'][packet_no-1]
        pickup = np.asarray(held['precision']['pickup'])
        pouch = np.eye(4)
        pouch[:3,:3] = held['feed_rotation']
        pouch[:3,3] = held['feed_center_m']
        tool_from_bag = np.linalg.inv(pickup) @ pouch
        pack = self.box([0.,0.,0.],[.040,.15,.20])  # allow flex and an off-centre pinch
        surfaces = list(self.fixture)
        board=self.route['fixture']['board_x_m']
        deck=self.route['fixture']['deck_z_m']
        if packet_no > 1:
            extent=.040+.026*(packet_no-2)
            surfaces.append(self.box([board-extent/2,-.135,deck+.092],[extent,.15,.184]))
        lo,hi = np.asarray(bounds)
        exclusion = self.box((lo+hi)/2,hi-lo+.10)
        def gap(a,b):
            return fcl.distance(a,b,self.request,fcl.DistanceResult())
        for index,(t0,t1) in enumerate(zip(path.curve.x,path.curve.x[1:])):
            # Bernstein bounds apply to any point of the polynomial interval.
            v = np.max(np.abs(path.velocity.c[:,index,7:14]),axis=0)
            steps = max(1,int(np.ceil((t1-t0)*sum(v)*.85/.003)))
            margin = .010  # two moving surfaces sweep at most 6 mm between checks
            for t in np.linspace(t0,t1,steps+1):
                poll()
                q = path.curve(t)
                frames = self.model.frames(dict(zip((*JOINTS,LEFT_FINGER),[*q,0.])))
                for name, items in self.links.items():
                    T = self.base_from_world @ frames[name]
                    for obj in items:
                        obj.setTransform(fcl.Transform(T[:3,:3],T[:3,3]))
                T = self.base_from_world @ frames[SHELF['tip_link']] @ tool_from_bag
                pack.setTransform(fcl.Transform(T[:3,:3], T[:3,3]))
                if any(gap(a,b) < margin for x,y in self.pairs for a in self.links[x] for b in self.links[y]):
                    return False
                active = [a for name in self.active for a in self.links[name]]
                if any(gap(a,b)<margin for a in [pack,*active] for b in [exclusion,*surfaces]):
                    return False
                if any(gap(a,exclusion)<margin for n in self.links if n not in self.active for a in self.links[n]):
                    return False
                if any(gap(pack,a)<margin for n in self.links if n not in
                       ('openarm_right_hand','openarm_right_left_finger','openarm_right_right_finger','openarm_right_link7')
                       for a in self.links[n]):
                    return False
        return True
