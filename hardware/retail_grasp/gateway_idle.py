"""Read the old gateway's lifecycle/claims before handing its CAN buses over."""
import rclpy
from controller_manager_msgs.srv import ListControllers, ListHardwareComponents

rclpy.init()
node = rclpy.create_node('cod_inspect_previous_owner')
def read(kind, service):
    client = node.create_client(kind, '/controller_manager/' + service)
    if not client.wait_for_service(timeout_sec=3):
        raise RuntimeError(service + ' unavailable')
    future = client.call_async(kind.Request())
    rclpy.spin_until_future_complete(node, future, timeout_sec=3)
    if not future.done() or not future.result():
        raise RuntimeError(service + ' timed out')
    return future.result()

components = read(ListHardwareComponents, 'list_hardware_components').component
controllers = read(ListControllers, 'list_controllers').controller
if {(h.name, h.class_type) for h in components} != {
        ('openarm_' + s + '_hardware', 'openarm_right_curl/RightArm') for s in ('left', 'right')}:
    raise SystemExit('old gateway has different hardware')
if any(i.is_claimed for h in components for i in h.command_interfaces):
    raise SystemExit('old gateway is holding joints; finish its supervised return before switching')
offline = all(h.state.label == 'unconfigured' and all(not i.is_available for i in h.command_interfaces)
              for h in components)
known = {'left_calibration_controller', 'right_joint_trajectory_controller', 'right_gripper_controller'}
if any(c.claimed_interfaces and (not offline or c.name not in known) for c in controllers):
    raise SystemExit('old gateway controllers are claiming hardware')
print('UNCONFIGURED' if offline else 'ENCODERS')
node.destroy_node()
rclpy.shutdown()
