"""Enable aligned depth on the surveyed chest D415 that supplies temporal MASt3R."""

import rclpy
from rcl_interfaces.msg import Parameter, ParameterType, ParameterValue
from rcl_interfaces.srv import GetParameters, SetParameters
from realsense2_camera_msgs.srv import DeviceInfo

CAMERA = '/camera/camera1'
SERIAL = '319522065801'
STREAMS = ['enable_depth', 'align_depth.enable']


def configure(node):
    def call(kind, suffix, request):
        client = node.create_client(kind, CAMERA + '/' + suffix)
        try:
            if not client.wait_for_service(timeout_sec=6.):
                raise RuntimeError(f'{CAMERA}/{suffix} unavailable')
            future = client.call_async(request)
            rclpy.spin_until_future_complete(node, future, timeout_sec=6.)
            if not future.done() or future.result() is None:
                raise RuntimeError(f'{CAMERA}/{suffix} timed out')
            return future.result()
        finally:
            node.destroy_client(client)

    device = call(DeviceInfo, 'device_info', DeviceInfo.Request())
    if device.serial_number != SERIAL:
        raise RuntimeError(f'Expected chest D415 {SERIAL}, found {device.serial_number}')
    def current():
        values = call(GetParameters, 'get_parameters', GetParameters.Request(names=STREAMS)).values
        if len(values) != len(STREAMS) or any(v.type != ParameterType.PARAMETER_BOOL for v in values):
            raise RuntimeError('Chest camera did not expose both depth switches')
        return [v.bool_value for v in values]
    for name, on in zip(STREAMS, current()):
        if not on:
            setting = Parameter(name=name, value=ParameterValue(type=ParameterType.PARAMETER_BOOL, bool_value=True))
            result = call(SetParameters, 'set_parameters', SetParameters.Request(parameters=[setting])).results
            if not result or not result[0].successful:
                raise RuntimeError(f'{name}: {result[0].reason if result else "no reply"}')
    if not all(current()):
        raise RuntimeError('Chest aligned depth still disabled')
    print(f'胸口 D415 {SERIAL} 已啟用對齊深度。', flush=True)


if __name__ == '__main__':
    rclpy.init(domain_id=4)
    node = rclpy.create_node('retail_chest_depth')
    try:
        configure(node)
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
