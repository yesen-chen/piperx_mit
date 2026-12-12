"""cuRobo description of the PiperX station, derived from the compiled MuJoCo station.

Written by build_station into models/curobo_root/ (ENPIRE_YAM_MODEL_ROOT layout):
  station_physics_fixed_fingers.urdf          one URDF, both arms, fingers fixed open
  curobo/yam_dual_isaacsim_physics_fixed_fingers.yml   cuRobo v1 robot config
  curobo/piperx_dual_segmentation_spheres.yml           dense spheres (depth masking)
  curobo/metrics_no_self_collision.yml        vendored from ENPIRE (static)
  assets -> ../assets

Names follow the YAM station so ENPIRE and ASPIRE need no code changes:
  links  base_link, <side>_arm, <side>_link_1..6, <side>_gripper_base,
         <side>_left_link_finger, <side>_right_link_finger, <side>_tcp,
         <side>_grasp (= MuJoCo <side>_grasp_site), <side>_camera_d405, play_table
  joints <side>_joint1..6 (revolute, servo limits minus LIMIT_MARGIN); the rest fixed

Frames come from the compiled MjModel, so URDF FK equals MuJoCo FK by construction.
Sphere fits are in each link frame (spheres.py); the planning set also becomes
MuJoCo collision geoms, with contact bits so only arm-arm and arm-table contacts
exist (what ENPIRE's MuJoCo trajectory validator reports).
"""

import warnings
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import numpy as np
import yaml
from scipy.spatial.transform import Rotation

from . import spheres as sp
from .arm import LIMIT_MARGIN, Q_MAX, Q_MIN

SIDES = ("left", "right")
ROOT_NAME = "curobo_root"
URDF_NAME = "station_physics_fixed_fingers.urdf"
CFG_NAME = "yam_dual_isaacsim_physics_fixed_fingers.yml"
SEG_NAME = "piperx_dual_segmentation_spheres.yml"
PLAN_R_MAX = 0.04
FINGER_R_MAX = 0.012      # fingertips work next to the table and objects: keep them tight
SEG_R_MAX = 0.02
SPHERE_BUFFER = 0.005
TABLE_CLEARANCE = 0.005   # table box top sits this far below the measured surface
BASE_FLOOR_GAP = 0.001    # base planning spheres stay this far above the box top

# MuJoCo contact bits: arm-arm and arm-table only, never within one arm.
BIT = {"left": 1, "right": 2, "table": 4, "left_base": 8, "right_base": 16}
CONTACT = {
    "left": (BIT["left"], BIT["right"] | BIT["table"] | BIT["right_base"]),
    "right": (BIT["right"], BIT["left"] | BIT["table"] | BIT["left_base"]),
    "left_base": (BIT["left_base"], BIT["right"]),
    "right_base": (BIT["right_base"], BIT["left"]),
    "table": (BIT["table"], BIT["left"] | BIT["right"]),
}

METRICS_NO_SELF_COLLISION = """\
## SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
## SPDX-License-Identifier: Apache-2.0
## Vendored unchanged from ENPIRE robot/models/station/curobo/metrics_no_self_collision.yml.

# cuRobo v0.8's self_collision_check=False does not propagate to the metrics
# rollout. ENPIRE performs full-trajectory collision validation with its
# calibrated MuJoCo model, so the duplicate cuRobo self-collision metric is
# intentionally omitted here.
rollout:
  constraint_cfg:
    scene_collision_cfg:
      weight: 5000.0
      use_sweep: false
      convert_to_binary: true
      activation_distance: 0.0
    cspace_cfg:
      weight: [5000.0, 5000.0, 5000.0, 5000.0, 5000.0]
      activation_distance: [0.0, 0.0, 0.0, 0.0, 0.0]
      cost_type: STATE

  convergence_cfg:
    tool_pose_cfg:
      weight: [1.0, 1.0]
      use_lie_group: false
    target_cspace_dist_cfg:
      weight: 0.0
    start_cspace_dist_cfg:
      weight: 0.001

scene_collision_checker_cfg:
  cache: null
  checker_type: PRIMITIVE
  max_distance: 10.0
"""


def _T(R=None, p=None):
    T = np.eye(4)
    if R is not None:
        T[:3, :3] = R
    if p is not None:
        T[:3, 3] = p
    return T


def _quat_R(q_wxyz):
    R = np.zeros(9)
    mujoco.mju_quat2Mat(R, np.asarray(q_wxyz, float))
    return R.reshape(3, 3)


def _rel(model, body):
    b = model.body(body)
    return _T(_quat_R(b.quat), b.pos)


def table_box(cfg):
    """(center, half sizes) of the table obstacle in the world, or None if not configured."""
    t = cfg.get("table")
    if not t:
        return None
    x0, x1 = sorted(float(v) for v in t["x_range"])
    y0, y1 = sorted(float(v) for v in t["y_range"])
    thick = float(t.get("thickness", 0.05))
    top = float(t["top_z"]) - TABLE_CLEARANCE
    return np.array([(x0 + x1) / 2, (y0 + y1) / 2, top - thick / 2]), np.array([(x1 - x0) / 2, (y1 - y0) / 2, thick / 2])


class Link:
    def __init__(self, name, parent=None, T=None, joint=None, axis=None, limits=None,
                 mesh=None, boxes=(), body=None, group=None, points=None):
        self.name, self.parent = name, parent
        self.T = _T() if T is None else T          # parent link -> this link at q = 0
        self.joint, self.axis, self.limits = joint, axis, limits
        self.mesh, self.boxes, self.body, self.group = mesh, list(boxes), body, group
        self.points = points                       # surface samples in this link frame
        self.plan, self.seg = [], []                 # [(center, radius)]


def describe(model, cfg, assets):
    """URDF link tree (with surface samples) for the compiled station model."""
    links = {"base_link": Link("base_link")}
    assets = Path(assets)

    def add(link):
        links[link.name] = link
        return link

    for side in SIDES:
        add(Link(f"{side}_arm", "base_link", _rel(model, f"{side}_arm"), mesh="base_link.stl",
                 body=f"{side}_arm", group=f"{side}_base"))
        parent = f"{side}_arm"
        for k in range(1, 7):
            jid = model.joint(f"{side}_joint{k}").id
            add(Link(f"{side}_link_{k}", parent, _rel(model, f"{side}_link{k}"), joint=f"{side}_joint{k}",
                     axis=model.jnt_axis[jid].copy(),
                     limits=(float(Q_MIN[k - 1] + LIMIT_MARGIN), float(Q_MAX[k - 1] - LIMIT_MARGIN)),
                     mesh=f"link{k}.stl", body=f"{side}_link{k}", group=side))
            parent = f"{side}_link_{k}"
        link6 = parent
        tcp = add(Link(f"{side}_tcp", link6, _rel(model, f"{side}_tcp")))
        add(Link(f"{side}_grasp", tcp.name, _T(p=model.site(f"{side}_grasp_site").pos.copy())))
        add(Link(f"{side}_gripper_base", link6, _rel(model, f"{side}_gripper_base"),
                 boxes=_boxes(model, f"{side}_gripper_base"), body=f"{side}_gripper_base", group=side))
        for finger, urdf_name in (("left_finger", "left_link_finger"), ("right_finger", "right_link_finger")):
            body = f"{side}_{finger}_link"
            jid = model.joint(f"{side}_{finger}").id
            lo, hi = model.jnt_range[jid]
            q_open = hi if abs(hi) > abs(lo) else lo
            T = _rel(model, body) @ _T(p=model.jnt_axis[jid] * q_open)
            add(Link(f"{side}_{urdf_name}", f"{side}_gripper_base", T, boxes=_boxes(model, body),
                     body=body, group=side))
        if cfg[side].get("wrist_camera"):
            add(Link(f"{side}_camera_d405", link6, _rel(model, f"{side}_camera_d405"), mesh="d405.stl",
                     body=f"{side}_camera_d405", group=side))
    table = table_box(cfg)
    if table is not None:
        add(Link("play_table", "base_link", _T(p=table[0]), boxes=[(table[1], np.zeros(3), np.eye(3))],
                 group="table"))
    for link in links.values():
        pts = []
        if link.mesh:
            pts.append(sp.sample_triangles(sp.load_stl(assets / link.mesh)))
        for half, pos, R in link.boxes:
            pts.append(sp.box_points(half, pos, R))
        link.points = np.vstack(pts) if pts else None
    return links


def _boxes(model, body):
    out = []
    for g in range(model.ngeom):
        if model.geom_bodyid[g] == model.body(body).id and model.geom_type[g] == mujoco.mjtGeom.mjGEOM_BOX:
            out.append((model.geom_size[g].copy(), model.geom_pos[g].copy(), _quat_R(model.geom_quat[g])))
    return out


def world_transforms(links, q=None):
    """{link: 4x4 world pose}; q maps joint name -> angle (missing = 0)."""
    q = q or {}
    out = {}

    def pose(name):
        if name in out:
            return out[name]
        link = links[name]
        if link.parent is None:
            out[name] = _T()
            return out[name]
        T = pose(link.parent) @ link.T
        if link.joint:
            T = T @ _T(Rotation.from_rotvec(link.axis * q.get(link.joint, 0.0)).as_matrix())
        out[name] = T
        return T

    for name in links:
        pose(name)
    return out


def fit(links, table):
    """Planning and segmentation spheres per collision link (link frames)."""
    floor = None if table is None else table[0][2] + table[1][2] + BASE_FLOOR_GAP
    T0 = world_transforms(links)
    for link in links.values():
        if link.points is None or link.name == "play_table":
            continue
        link.seg = sp.fit_spheres(link.points, SEG_R_MAX)
        pts = link.points
        if link.group and link.group.endswith("_base") and floor is not None:
            # The fixed base stands on the table: cover it from the bottom up, but
            # keep every planning sphere above the table box, or the start state
            # is "in collision" before anything moves.
            R, p = T0[link.name][:3, :3], T0[link.name][:3, 3]
            z_world = pts @ R[2] + p[2]
            cut = z_world.min()
            while True:
                link.plan = sp.fit_spheres(pts[z_world >= cut], PLAN_R_MAX)
                lowest = min((R @ c + p)[2] - r for c, r in link.plan)
                if lowest >= floor or cut > z_world.max():
                    break
                cut += 0.005
        else:
            link.plan = sp.fit_spheres(pts, FINGER_R_MAX if "finger" in link.name else PLAN_R_MAX)


def collision_links(links):
    return [n for n, l in links.items() if l.plan]


def self_collision_ignore(links, configs):
    """Same-arm pairs cuRobo must not check: adjacent, grandparent, or touching at a known-good pose."""
    names = collision_links(links)
    side_of = {n: next((s for s in SIDES if n.startswith(f"{s}_")), None) for n in names}

    def ancestors(n):
        out, cur = [], links[n].parent
        while cur is not None:
            out.append(cur)
            cur = links[cur].parent
        return out

    near = {}
    for n in names:
        chain = [a for a in ancestors(n) if a in names][:2]
        near[n] = set(chain)
    ignore = {n: set() for n in names}
    for a in names:
        for b in near[a]:
            ignore[min(a, b)].add(max(a, b))
    for q in configs:
        T = world_transforms(links, q)
        world = {n: sp.transform_spheres(links[n].plan, T[n][:3, :3], T[n][:3, 3]) for n in names}
        for i, a in enumerate(names):
            for b in names[i + 1:]:
                if side_of[a] is None or side_of[a] != side_of[b]:
                    continue
                if _overlap(world[a], world[b], 2 * SPHERE_BUFFER):
                    ignore[min(a, b)].add(max(a, b))
    return {k: sorted(v) for k, v in ignore.items() if v}


def _overlap(sa, sb, margin=0.0):
    for ca, ra in sa:
        for cb, rb in sb:
            if np.linalg.norm(ca - cb) < ra + rb + margin:
                return True
    return False


def _rpy(R):
    with warnings.catch_warnings():
        # Gimbal lock (pitch = +-90 deg, e.g. joint5) still returns angles that
        # reproduce R; the FK parity test checks it.
        warnings.simplefilter("ignore", UserWarning)
        return Rotation.from_matrix(R).as_euler("xyz")


def _fmt(v):
    return " ".join(f"{float(x):.9g}" for x in v)


def urdf_xml(links, name="piperx_station"):
    robot = ET.Element("robot", name=name)
    for link in links.values():
        el = ET.SubElement(robot, "link", name=link.name)
        if link.mesh:
            for tag in ("visual", "collision"):
                g = ET.SubElement(ET.SubElement(el, tag), "geometry")
                ET.SubElement(g, "mesh", filename=f"assets/{link.mesh}")
        for half, pos, R in link.boxes:
            for tag in ("visual", "collision"):
                v = ET.SubElement(el, tag)
                ET.SubElement(v, "origin", xyz=_fmt(pos), rpy=_fmt(_rpy(R)))
                ET.SubElement(ET.SubElement(v, "geometry"), "box", size=_fmt(2 * half))
        if link.parent is None:
            continue
        j = ET.SubElement(robot, "joint", name=link.joint or f"{link.name}_joint",
                          type="revolute" if link.joint else "fixed")
        ET.SubElement(j, "origin", xyz=_fmt(link.T[:3, 3]), rpy=_fmt(_rpy(link.T[:3, :3])))
        ET.SubElement(j, "parent", link=link.parent)
        ET.SubElement(j, "child", link=link.name)
        if link.joint:
            ET.SubElement(j, "axis", xyz=_fmt(link.axis))
            ET.SubElement(j, "limit", lower=f"{link.limits[0]:.9g}", upper=f"{link.limits[1]:.9g}",
                          effort="100", velocity="3")
    ET.indent(robot)
    return ET.tostring(robot, encoding="unicode")


def _sphere_yaml(link_spheres):
    return {n: [{"center": [round(float(x), 5) for x in c], "radius": round(float(r), 4)} for c, r in s]
            for n, s in link_spheres.items()}


def robot_cfg(links, cfg, ignore):
    names = collision_links(links)
    retract = []
    for side in SIDES:
        retract += np.radians(cfg[side].get("hover_joint_deg", [0, 70, -40, 0, 0, 0])).round(5).tolist()
    joints = [f"{s}_joint{k}" for s in SIDES for k in range(1, 7)]
    return {"robot_cfg": {"kinematics": {
        "urdf_path": f"../{URDF_NAME}",
        "asset_root_path": ".",
        "base_link": "base_link",
        "ee_link": "left_grasp",
        "link_names": ["left_grasp", "right_grasp"],
        "lock_joints": None,
        "extra_links": None,
        "collision_link_names": names,
        "collision_spheres": _sphere_yaml({n: links[n].plan for n in names}),
        "collision_sphere_buffer": SPHERE_BUFFER,
        "extra_collision_spheres": {},
        "self_collision_ignore": ignore,
        "self_collision_buffer": {n: 0.0 for n in names},
        "use_global_cumul": True,
        "mesh_link_names": names,
        "cspace": {
            "joint_names": joints,
            "retract_config": retract,
            "null_space_weight": [1.0] * 12,
            "cspace_distance_weight": [1.0] * 12,
            "max_jerk": 500.0,
            "max_acceleration": 15.0,
        },
    }}}


def add_collision_geoms(spec, links):
    """Planning spheres (and the table) as MuJoCo collision geoms for the trajectory validator."""
    floor = next((g for g in spec.geoms if g.name == "floor"), None)
    if floor is not None:
        floor.contype = floor.conaffinity = 0
    for link in links.values():
        if link.name == "play_table":
            half, _, _ = link.boxes[0]
            ct, ca = CONTACT["table"]
            spec.worldbody.add_geom(name="play_table", type=mujoco.mjtGeom.mjGEOM_BOX, size=half,
                                    pos=link.T[:3, 3], contype=ct, conaffinity=ca, group=3,
                                    rgba=(0.55, 0.45, 0.35, 1))
            continue
        if not link.plan or not link.body:
            continue
        body = spec.body(link.body)
        # A URDF finger frame is the MuJoCo finger body at full open, so the same
        # local centers apply and MuJoCo moves them with the finger slide.
        ct, ca = CONTACT[link.group]
        for i, (c, r) in enumerate(link.plan):
            body.add_geom(name=f"{link.name}_sphere{i}", type=mujoco.mjtGeom.mjGEOM_SPHERE,
                          size=(r, 0, 0), pos=c, contype=ct, conaffinity=ca, group=3, density=0,
                          rgba=(1, 0.5, 0, 0.3))


def write(root, links, cfg, ignore, header):
    root = Path(root)
    (root / "curobo").mkdir(parents=True, exist_ok=True)
    assets = root / "assets"
    if not assets.exists():
        assets.symlink_to(Path("..") / "assets")
    (root / URDF_NAME).write_text(f"<?xml version=\"1.0\"?>\n<!--\n{header}\n-->\n" + urdf_xml(links) + "\n")
    text = "# " + header.replace("\n", "\n# ") + "\n" + yaml.safe_dump(robot_cfg(links, cfg, ignore), sort_keys=False)
    (root / "curobo" / CFG_NAME).write_text(text)
    names = collision_links(links)
    seg = {"schema_version": 1,
           "purpose": "Segmentation-only spheres: remove the live robot from camera point clouds. "
                      f"NOT the planning set in {CFG_NAME}.",
           "generated_by": "python -m piperx_mit.build_station",
           "generated_from": URDF_NAME,
           "surface_radius_m": SEG_R_MAX,
           "collision_spheres": _sphere_yaml({n: links[n].seg for n in names})}
    (root / "curobo" / SEG_NAME).write_text(yaml.safe_dump(seg, sort_keys=False))
    (root / "curobo" / "metrics_no_self_collision.yml").write_text(METRICS_NO_SELF_COLLISION)


def build(spec, model, cfg, out_dir, assets, header):
    """Fit, add MuJoCo collision geoms to `spec`, and write the cuRobo root. Returns the link tree."""
    links = describe(model, cfg, assets)
    fit(links, table_box(cfg))
    ignore = self_collision_ignore(links, [{}, hover_q(cfg)])
    add_collision_geoms(spec, links)
    write(out_dir, links, cfg, ignore, header)
    return links, ignore


def hover_q(cfg):
    return {f"{side}_joint{k}": float(v) for side in SIDES
            for k, v in enumerate(np.radians(cfg[side].get("hover_joint_deg", [0, 70, -40, 0, 0, 0])), 1)}
