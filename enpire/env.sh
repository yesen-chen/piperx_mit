# Point ENPIRE at the PiperX station. Usage:  source piperx_mit/enpire/env.sh
# Requires both patches applied to ENPIRE (based on 99ee90a):
#   git -C third_party/ENPIRE apply ../../piperx_mit/enpire/0001-robot-poses-override.patch
#   git -C third_party/ENPIRE apply ../../piperx_mit/enpire/0002-station-delta-ee-switches.patch
# Delta-EE: seed the accumulator from the commanded reset pose (PiperX sags
# ~10 mm under gravity at hover) and skip YAM's right-arm fixture Z re-anchor.
# ENPIRE camera lists must not include "right" until the right arm has a D405
# (the station model only has left_camera_d405 and top_camera_d405).
_PIPERX_MODELS="$(cd "$(dirname "${BASH_SOURCE[0]}")/../models" && pwd)"
export CAP_TOP_CAMERA_BACKEND=realsense
export YAM_STATION_CALIBRATED_XML_PATH="$_PIPERX_MODELS/piperx_station.xml"
export ENPIRE_ROBOT_POSES_JSON="$_PIPERX_MODELS/piperx_poses.json"
export ENPIRE_DELTA_EE_SEED=command
export ENPIRE_RIGHT_FIXTURE_Z_REANCHOR=0
unset _PIPERX_MODELS
