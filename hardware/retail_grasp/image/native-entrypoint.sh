#!/usr/bin/env bash
set -e
# A locally available Humble base may have its own gateway entrypoint and DDS profile.
if [[ -z ${FASTRTPS_DEFAULT_PROFILES_FILE:-} ]]; then unset FASTRTPS_DEFAULT_PROFILES_FILE; fi
source /root/openarm/environment.sh "${ROS_DOMAIN_ID:-0}" >/dev/null
exec "$@"
