# Point ENPIRE at the PiperX station. Usage:  source piperx_mit/enpire/env.sh
# Requires 0001-robot-poses-override.patch applied to ENPIRE (based on 99ee90a):
#   git -C third_party/ENPIRE apply ../../piperx_mit/enpire/0001-robot-poses-override.patch
# ENPIRE camera lists must not include "right" until the right arm has a D405
# (the station model only has left_camera_d405 and top_camera_d405).
_PIPERX_MODELS="$(cd "$(dirname "${BASH_SOURCE[0]}")/../models" && pwd)"
export CAP_TOP_CAMERA_BACKEND=realsense
export YAM_STATION_CALIBRATED_XML_PATH="$_PIPERX_MODELS/piperx_station.xml"
export ENPIRE_ROBOT_POSES_JSON="$_PIPERX_MODELS/piperx_poses.json"
unset _PIPERX_MODELS
