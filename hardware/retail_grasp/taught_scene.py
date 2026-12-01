"""RViz markers for the same robot-base fixture and lower pinch used by the native trial."""
import numpy as np
from scipy.spatial.transform import Rotation
from visualization_msgs.msg import Marker

from taught import load_route


def markers():
    data = load_route()
    finger = data['packets'][0]
    feed = np.array(finger['feed_center_m'])
    grasp = feed + np.asarray(finger['feed_rotation']) @ data['grasp_offset_packet_m']
    board, deck = data['fixture']['board_x_m'], data['fixture']['deck_z_m']
    feed_x, feed_y, _ = data['fixture']['pickup_center_m']
    feed_y -= data['grasp_offset_packet_m'][2]
    geometries = [
        ('white_table', (.04, feed_y - .035, .026),
         (.23, .35, .030), (.82, .82, .82), Marker.CUBE),
        ('shelf', (board-.102, -.13, deck-.020), (.204, .30, .040), (.32, .34, .34), Marker.CUBE),
        ('shelf_back', (board+.009, -.13, deck+.130), (.018, .33, .26), (.38, .25, .15), Marker.CUBE),
        ('receiving_foam', (feed_x + .015, feed_y, .059), (.009, .17, .036), (.08, .1, .1), Marker.CUBE),
        ('registered_packet', feed, (.014, .118, .168), (.92, .54, .14), Marker.CUBE),
        ('lower_pinch', grasp, (.014, .014, .014), (.20, .93, .45), Marker.SPHERE),
    ]
    result = []
    for i, (name, position, size, colour, kind) in enumerate(geometries):
        m = Marker(ns='taught_'+name, id=i, type=kind)
        m.header.frame_id = data['frame']
        m.pose.orientation.w = 1.0
        m.pose.position.x, m.pose.position.y, m.pose.position.z = map(float, position)
        m.scale.x, m.scale.y, m.scale.z = size
        m.color.r, m.color.g, m.color.b = colour
        m.color.a = .9 if kind == Marker.SPHERE else .38
        if name == 'registered_packet':
            q = Rotation.from_matrix(finger['feed_rotation']).as_quat()
            m.pose.orientation.x, m.pose.orientation.y, m.pose.orientation.z, m.pose.orientation.w = map(float, q)
            m.color.a = .22
        result.append(m)
    return result
