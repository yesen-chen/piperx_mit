"""Build the bimanual PiperX MuJoCo station from the station yaml and tool TCPs.

    python -m piperx_mit.build_station [--config station/piperx_dual.yaml] [--out models/piperx_station.xml]

The output follows ENPIRE's YAM station.xml contract so YamKinematics can load
it through YAM_STATION_CALIBRATED_XML_PATH:
  bodies    left_arm / right_arm (base pose from the yaml)
  joints    <side>_joint1..6, <side>_left_finger, <side>_right_finger
  qpos      L arm [0:6], L fingers [6:8], R arm [8:14], R fingers [14:16]
  actuators <side>_joint1..6 + <side>_gripper, ctrlrange = arm.Q_MIN/Q_MAX
  cameras   <side>_camera_d405 (if configured), top_camera_d405

Frames on each arm, all children of <side>_link6 (= flange):
  <side>_flange_site  flange, zero offset (what firmware get_flange_pose reports)
  <side>_tcp          body at the flange origin, rotated to the TCP orientation
                      (YAM semantics; ENPIRE adds grasp offsets along its z)
  <side>_tcp_site     origin of <side>_tcp
  <side>_grasp_site   the TCP = flange * tool.tcp; ENPIRE's IK target
Meshes and finger boxes are visual. Collision is the cuRobo planning sphere set
(group 3), with contact bits so only arm-arm and arm-table contacts exist; the
table box comes from the yaml "table" section.

Also writes models/piperx_poses.json (reset "home", hover joints and their FK
grasp pose) for ENPIRE_ROBOT_POSES_JSON, and the cuRobo description in
models/curobo_root/ (see build_curobo); rebuild whenever bases, tools or table change.
"""

import argparse
import json
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import numpy as np
import yaml
from scipy.spatial.transform import Rotation

from . import build_curobo
from .arm import LIMIT_MARGIN, Q_MAX, Q_MIN
from .gravity import Tool, _rpy
from .server import PIPER_KD, PIPER_KP

REPO = Path(__file__).resolve().parents[1]
MODELS = REPO / "models"
URDF = MODELS / "urdf" / "piper_x_description.urdf"
DEFAULT_CONFIG = REPO / "station" / "piperx_dual.yaml"
DEFAULT_OUT = MODELS / "piperx_station.xml"
SIDES = ("left", "right")

# piper_x_with_gripper_description.xacro: gripper_base on the flange, fingers on gripper_base.
GRIPPER_BASE = ((0, 0, 0.0045), (0, 0, 1.5707963))
FINGERS = (  # (name, origin rpy, axis, range)
    ("left_finger", (1.5707963, 0, 0), (0, 0, 1), (0.0, 0.05)),
    ("right_finger", (1.5707963, 0, -3.1415926), (0, 0, -1), (-0.05, 0.0)),
)
FINGER_Z = 0.138
GRIPPER_BASE_INERTIAL = (0.45, (-0.000184, 0.0000805, 0.0321437),
                         (0.00092934, 0.00071447, 0.00039442, 0.00000034, -0.00000738, 0.00000005))
FINGER_INERTIAL = (0.025, (0.00065, -0.04919, 0.00972),
                   (0.00007371, 0.00000781, 0.0000747, -0.00000113, 0.00000021, -0.00001372))
GRIPPER_KP, GRIPPER_KD = 100.0, 10.0

D405 = dict(resolution=(1280, 720), sensor_size=(0.003896, 0.00214), focal_length=(0.00193, 0.00193))
BLACK, GREY, WHITE = (0.25, 0.25, 0.25, 1), (0.6, 0.6, 0.62, 1), (0.9, 0.9, 0.9, 1)


def rpy_quat(rpy_rad):
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, _rpy(*rpy_rad).flatten())
    return q


def _floats(text, n=3):
    v = [float(x) for x in (text or "").split()]
    return v if v else [0.0] * n


def parse_urdf(path=URDF):
    """Links (inertial, mesh file) and the joint1..6 chain of the arm URDF."""
    root = ET.parse(path).getroot()
    links = {}
    for link in root.findall("link"):
        inertial = link.find("inertial")
        mesh = link.find("collision/geometry/mesh")
        info = {"mesh": Path(mesh.get("filename")).name if mesh is not None else None}
        if inertial is not None:
            o = inertial.find("origin")
            if o is not None and any(_floats(o.get("rpy"))):
                raise ValueError(f"{link.get('name')}: rotated inertial frames are not supported")
            i = inertial.find("inertia").attrib
            info["inertial"] = (
                float(inertial.find("mass").get("value")),
                _floats(o.get("xyz") if o is not None else None),
                [float(i[k]) for k in ("ixx", "iyy", "izz", "ixy", "ixz", "iyz")],
            )
        links[link.get("name")] = info
    joints = []
    for k in range(1, 7):
        j = root.find(f"joint[@name='joint{k}']")
        o = j.find("origin")
        joints.append({
            "parent": j.find("parent").get("link"),
            "child": j.find("child").get("link"),
            "xyz": _floats(o.get("xyz")),
            "rpy": _floats(o.get("rpy")),
            "axis": _floats(j.find("axis").get("xyz")),
        })
    return links, joints


def load_config(path=DEFAULT_CONFIG):
    cfg = yaml.safe_load(Path(path).read_text())
    for side in SIDES:
        s = cfg[side]
        s["base_xyz"] = [float(x) for x in s["base_xyz"]]
        s["base_rpy_deg"] = [float(x) for x in s.get("base_rpy_deg", [0, 0, 0])]
        s["tool_obj"] = Tool.load(s["tool"])
    return cfg


def _inertial(body, inertial):
    mass, com, full = inertial
    body.explicitinertial = True
    body.mass = mass
    body.ipos = com
    body.fullinertia = full


def _visual_mesh(body, mesh, rgba=BLACK):
    body.add_geom(type=mujoco.mjtGeom.mjGEOM_MESH, meshname=mesh, contype=0, conaffinity=0,
                  group=2, density=0, rgba=rgba)


def _visual_box(body, size, pos, rgba=GREY):
    body.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=size, pos=pos, contype=0, conaffinity=0,
                  group=2, density=0, rgba=rgba)


def _add_camera(parent, side, cam):
    body = parent.add_body(name=f"{side}_camera_d405", pos=cam["xyz"],
                           quat=rpy_quat(np.radians(cam.get("rpy_deg", [0, 0, 0]))))
    _visual_mesh(body, "camera_d405", rgba=(0.79, 0.82, 0.93, 1))
    frame = body.add_body(name=f"{side}_camera_frame", pos=(0.009, 0, 0), quat=(0, 0, 0, 1))
    frame.add_camera(name=f"{side}_camera_d405", quat=(0, 1, 0, 0), **D405)


def _add_gripper(link6, side, tool):
    gb = link6.add_body(name=f"{side}_gripper_base", pos=GRIPPER_BASE[0], quat=rpy_quat(GRIPPER_BASE[1]))
    _inertial(gb, GRIPPER_BASE_INERTIAL)
    _visual_box(gb, (0.035, 0.06, 0.03), (0, 0, 0.03), BLACK)
    _visual_box(gb, (0.012, 0.055, 0.03), (0, 0, 0.09), BLACK)
    half = tool.tcp.gripper_max_m / 2
    for name, rpy, axis, rng in FINGERS:
        f = gb.add_body(name=f"{side}_{name}_link", pos=(0, 0, FINGER_Z), quat=rpy_quat(rpy))
        _inertial(f, FINGER_INERTIAL)
        lo, hi = (0.0, half) if rng[0] == 0 else (-half, 0.0)
        f.add_joint(name=f"{side}_{name}", type=mujoco.mjtJoint.mjJNT_SLIDE, axis=axis, range=(lo, hi),
                    armature=0.1)
        _visual_box(f, (0.008, 0.035, 0.004), (0, -0.03, 0.01), GREY)


def _add_arm(spec, side, scfg, links, joints):
    tool = scfg["tool_obj"]
    arm = spec.worldbody.add_body(name=f"{side}_arm", pos=scfg["base_xyz"],
                                  quat=rpy_quat(np.radians(scfg["base_rpy_deg"])))
    base = links["base_link"]
    _inertial(arm, base["inertial"])
    _visual_mesh(arm, "base_link", WHITE)
    parent = arm
    for k, j in enumerate(joints, start=1):
        link = links[j["child"]]
        body = parent.add_body(name=f"{side}_link{k}", pos=j["xyz"], quat=rpy_quat(j["rpy"]))
        _inertial(body, link["inertial"])
        body.add_joint(name=f"{side}_joint{k}", type=mujoco.mjtJoint.mjJNT_HINGE, axis=j["axis"],
                       range=(float(Q_MIN[k - 1]), float(Q_MAX[k - 1])), frictionloss=0.1)
        _visual_mesh(body, j["child"], WHITE if k in (2, 3) else BLACK)
        parent = body
    link6 = parent
    link6.add_site(name=f"{side}_flange_site", size=(0.008, 0, 0), rgba=(0, 0, 1, 1))
    R, p = tool.tcp.frame
    tcp = link6.add_body(name=f"{side}_tcp", quat=rpy_quat(np.radians(tool.tcp.rpy_deg)))
    tcp.add_site(name=f"{side}_tcp_site", size=(0.006, 0, 0), rgba=(1, 0, 0, 1))
    tcp.add_site(name=f"{side}_grasp_site", pos=R.T @ p, size=(0.006, 0, 0), rgba=(0, 1, 0, 1))
    _add_gripper(link6, side, tool)
    if scfg.get("wrist_camera"):
        _add_camera(link6, side, scfg["wrist_camera"])


def _add_actuators(spec, side, tool):
    for k in range(6):
        kp, kd = float(PIPER_KP[k]), float(PIPER_KD[k])
        spec.add_actuator(name=f"{side}_joint{k + 1}", target=f"{side}_joint{k + 1}",
                          trntype=mujoco.mjtTrn.mjTRN_JOINT, biastype=mujoco.mjtBias.mjBIAS_AFFINE,
                          gainprm=[kp] + [0] * 9, biasprm=[0, -kp, -kd] + [0] * 7,
                          ctrlrange=(float(Q_MIN[k]), float(Q_MAX[k])),
                          ctrllimited=mujoco.mjtLimited.mjLIMITED_TRUE)
    spec.add_actuator(name=f"{side}_gripper", target=f"{side}_left_finger",
                      trntype=mujoco.mjtTrn.mjTRN_JOINT, biastype=mujoco.mjtBias.mjBIAS_AFFINE,
                      gainprm=[GRIPPER_KP] + [0] * 9, biasprm=[0, -GRIPPER_KP, -GRIPPER_KD] + [0] * 7,
                      ctrlrange=(0.0, tool.tcp.gripper_max_m / 2),
                      ctrllimited=mujoco.mjtLimited.mjLIMITED_TRUE)


def build_spec(cfg, urdf=URDF, meshdir=MODELS / "assets"):
    links, joints = parse_urdf(urdf)
    spec = mujoco.MjSpec()
    spec.modelname = "piperx_station"
    spec.compiler.degree = False
    spec.compiler.autolimits = True
    spec.meshdir = str(meshdir)
    spec.visual.global_.offwidth, spec.visual.global_.offheight = 1920, 1080
    spec.visual.scale.framelength, spec.visual.scale.framewidth = 0.1, 0.005
    for name in [n for n, l in links.items() if l["mesh"]]:
        spec.add_mesh(name=name, file=links[name]["mesh"])
    spec.add_mesh(name="camera_d405", file="d405.stl")
    spec.worldbody.add_geom(name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=(0, 0, 0.05),
                            rgba=(0.2, 0.3, 0.4, 1))
    spec.worldbody.add_light(pos=(0, 0, 1.5), dir=(0, 0, -1), type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL)
    for side in SIDES:
        _add_arm(spec, side, cfg[side], links, joints)
    top = cfg["top_camera"]
    cam = spec.worldbody.add_body(name="top_camera_d405", pos=top["xyz"], quat=top["quat_wxyz"])
    cam.add_site(name="top_camera_site", size=(0.01, 0, 0), rgba=(0, 1, 1, 1))
    _visual_mesh(cam, "camera_d405", (0.2, 0.2, 0.2, 1))
    cam.add_camera(name="top_camera_d405", fovy=58.0869, resolution=(1280, 720))
    for side in SIDES:
        eq = spec.add_equality(type=mujoco.mjtEq.mjEQ_JOINT, name1=f"{side}_left_finger",
                               name2=f"{side}_right_finger")
        eq.data[:5] = [0, -1, 0, 0, 0]
    for side in SIDES:
        _add_actuators(spec, side, cfg[side]["tool_obj"])
    return spec


def header(cfg, config_path):
    return "<!--\n" + header_text(cfg, config_path) + "\n-->\n"


def header_text(cfg, config_path):
    lines = [
        "GENERATED by python -m piperx_mit.build_station - edit the yaml/tool files, not this file.",
        f"config: {config_path}",
        f"urdf: {URDF.relative_to(REPO)} (agx_arm_urdf piper_x, MIT)",
        f"base_source: {cfg.get('base_source', 'default')}",
    ]
    for side in SIDES:
        s, t = cfg[side], cfg[side]["tool_obj"]
        cam = s.get("wrist_camera")
        lines += [
            f"{side}: base_xyz={s['base_xyz']} base_rpy_deg={s['base_rpy_deg']}",
            f"{side}: tool={t.name} grasp_site={t.tcp.label} tcp_xyz={t.tcp.xyz.tolist()} "
            f"tcp_rpy_deg={t.tcp.rpy_deg.tolist()} gripper_max_m={t.tcp.gripper_max_m}",
            f"{side}: wrist_camera={'none' if not cam else cam.get('source', 'unknown')}",
        ]
    lines.append(f"top_camera: {cfg['top_camera'].get('source', 'unknown')}")
    table = cfg.get("table")
    lines.append(f"table: {'none (no table obstacle)' if not table else table.get('source', 'unknown')}")
    return "\n".join("  " + x for x in lines)


def robot_poses(model, cfg):
    """ENPIRE reset/hover targets (constants.py layout) for this station."""
    data = mujoco.MjData(model)
    joints, ee = {}, {}
    for side, start in (("left", 0), ("right", 8)):
        q = np.radians(cfg[side].get("hover_joint_deg", [0, 70, -40, 0, 0, 0]))
        if np.any(q < Q_MIN + LIMIT_MARGIN) or np.any(q > Q_MAX - LIMIT_MARGIN):
            raise ValueError(f"{side}.hover_joint_deg {np.degrees(q).round(1).tolist()} is outside arm limits")
        data.qpos[start:start + 6] = q
        joints[f"{side}_joint_pos"] = q.round(5).tolist()
        joints[f"{side}_gripper_pos"] = [0.0]
    mujoco.mj_kinematics(model, data)
    for side in SIDES:
        site = data.site(f"{side}_grasp_site")
        rpy = Rotation.from_matrix(site.xmat.reshape(3, 3)).as_euler("xyz", degrees=True)
        ee[side] = {"position": site.xpos.round(4).tolist(), "rpy_deg": rpy.round(3).tolist(),
                    "gripper_pos": [0.0]}
    home = {f"{s}_{k}": [0.0] * n for s in SIDES for k, n in (("joint_pos", 6), ("gripper_pos", 1))}
    return {"frame": "station world; HOVER_EE_POSE is <side>_grasp_site (TCP)",
            "DEFAULT_RESET_JOINT_STATE": home, "HOVER_JOINT_POSE": joints, "HOVER_EE_POSE": ee}


def build(config_path=DEFAULT_CONFIG, out=DEFAULT_OUT):
    config_path, out = Path(config_path), Path(out)
    cfg = load_config(config_path)
    spec = build_spec(cfg, meshdir=out.parent / "assets")
    try:
        shown = config_path.resolve().relative_to(REPO)
    except ValueError:
        shown = config_path
    out.parent.mkdir(parents=True, exist_ok=True)
    build_curobo.build(spec, spec.compile(), cfg, out.parent / build_curobo.ROOT_NAME,
                       out.parent / "assets", header_text(cfg, shown))
    model = spec.compile()
    xml = spec.to_xml().replace(f'meshdir="{spec.meshdir}/"', 'meshdir="assets/"') \
                       .replace(f'meshdir="{spec.meshdir}"', 'meshdir="assets/"')
    out.write_text(header(cfg, shown) + xml)
    poses = robot_poses(model, cfg)
    poses["model"] = out.name
    out.with_name(out.stem.replace("_station", "") + "_poses.json").write_text(json.dumps(poses, indent=2) + "\n")
    return out, cfg


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(DEFAULT_CONFIG))
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    args = ap.parse_args(argv)
    out, cfg = build(args.config, args.out)
    model = mujoco.MjModel.from_xml_path(str(out))
    print(f"wrote {out}  nq={model.nq} nu={model.nu}  (+ {out.stem.replace('_station', '')}_poses.json)")
    for side in SIDES:
        t = cfg[side]["tool_obj"]
        print(f"  {side}: base={cfg[side]['base_xyz']} rpy_deg={cfg[side]['base_rpy_deg']}  "
              f"tool={t.name}  grasp_site={t.tcp.label} xyz={t.tcp.xyz.tolist()}")
    if cfg.get("base_source", "default") == "default":
        print("  NOTE base poses are YAM defaults, not measured (base_source: default)")


if __name__ == "__main__":
    main()
