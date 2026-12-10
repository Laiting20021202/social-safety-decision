# Source from openarm-dev's interactive shell before the operator starts ROS.
source /root/openarm/environment.sh 4 >/dev/null
export ROS_LOCALHOST_ONLY=0 RMW_IMPLEMENTATION=rmw_fastrtps_cpp
