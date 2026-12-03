ARG BASE_IMAGE=ros:humble-ros-base-jammy
FROM ${BASE_IMAGE}
SHELL ["/bin/bash", "-ec"]
RUN needed=(); for p in build-essential cmake patch iproute2 procps libgl1-mesa-dri python3-colcon-common-extensions python3-numpy python3-scipy ros-humble-controller-manager ros-humble-joint-state-broadcaster ros-humble-joint-trajectory-controller ros-humble-forward-command-controller ros-humble-robot-state-publisher ros-humble-hardware-interface ros-humble-rviz2 ros-humble-kdl-parser ros-humble-urdf ros-humble-xacro liborocos-kdl-dev; do \
        [[ "$(dpkg-query -W -f='${db:Status-Status}' "$p" 2>/dev/null || true)" == installed ]] || needed+=("$p"); done; \
    if ((${#needed[@]})); then apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends "${needed[@]}"; fi
RUN if ! command -v pip3 >/dev/null; then apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends python3-pip; fi && \
    python3 -m pip install --no-cache-dir --only-binary=:all: python-fcl==0.7.0.8 trimesh==4.10.0 && \
    python3 -c 'import fcl, trimesh'
COPY source/ /root/openarm/
WORKDIR /root/openarm/ros2_ws
RUN source /opt/ros/humble/setup.bash && \
    colcon build --packages-select openarm_can --cmake-args -DBUILD_TESTING=OFF -DCMAKE_BUILD_TYPE=Release && \
    source install/setup.bash && \
    colcon build --packages-select openarm_description openarm_hardware openarm_bringup --symlink-install \
        --cmake-args -DBUILD_TESTING=OFF -DCMAKE_BUILD_TYPE=Release && \
    source /root/openarm/environment.sh 0 && ros2 pkg prefix openarm_hardware && \
    python3 -c 'import ctypes; from ament_index_python.packages import get_package_prefix; ctypes.CDLL(get_package_prefix("openarm_hardware") + "/lib/libopenarm_hardware.so")' && \
    chmod o+x /root && chmod -R a+rX /root/openarm
COPY native-entrypoint.sh /usr/local/bin/openarm-native-env
ENV ROS_DOMAIN_ID=0 ROS_LOCALHOST_ONLY=0 RMW_IMPLEMENTATION=rmw_fastrtps_cpp FASTRTPS_DEFAULT_PROFILES_FILE=""
ENTRYPOINT ["/bin/bash", "/usr/local/bin/openarm-native-env"]
LABEL org.laiting.openarm.role="native-test" org.laiting.openarm.source="3eaa3361d84866394ff5fa9865514aed80af4833"
CMD ["sleep", "infinity"]
