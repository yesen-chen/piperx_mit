"""cuRobo description (models/curobo_root) built from the station: names, FK, spheres, contacts.

CPU only. The GPU checks against ENPIRE's and ASPIRE's cuRobo are curobo_check --offline.
"""

import copy
import tempfile
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

try:
    import mujoco
    import yaml
    from scipy.spatial.transform import Rotation

    from piperx_mit import build_curobo as bc
    from piperx_mit import build_station as bs
    from piperx_mit import spheres as sp
except ImportError as e:  # model tooling is optional for the servo itself
    raise unittest.SkipTest(f"mujoco/scipy/yaml not installed: {e}")

from piperx_mit.arm import Q_MAX, Q_MIN

ASPIRE_YAM_CFG = (bs.REPO.parent / "third_party" / "ASPIRE" / "src" / "cap_harness" / "yam_real"
                  / "description" / "station" / "curobo" / "yam_dual_isaacsim_physics_fixed_fingers.yml")
TABLE = {"top_z": 0.0, "x_range": [-0.15, 0.75], "y_range": [-0.85, 0.30], "thickness": 0.05,
         "source": "test"}


def parse_urdf_tree(path):
    root = ET.parse(path).getroot()
    joints = {j.find("child").get("link"): j for j in root.findall("joint")}

    def vec(text):
        return np.array([float(x) for x in text.split()])

    def fk(link, q):
        if link not in joints:
            return np.eye(4)
        j = joints[link]
        o = j.find("origin")
        T = np.eye(4)
        T[:3, :3] = Rotation.from_euler("xyz", vec(o.get("rpy"))).as_matrix()
        T[:3, 3] = vec(o.get("xyz"))
        T = fk(j.find("parent").get("link"), q) @ T
        if j.get("type") == "revolute":
            J = np.eye(4)
            J[:3, :3] = Rotation.from_rotvec(vec(j.find("axis").get("xyz")) * q.get(j.get("name"), 0.0)).as_matrix()
            T = T @ J
        return T

    return root, fk


class CuroboDescriptionTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        out = Path(cls.tmp.name)
        (out / "assets").symlink_to(bs.MODELS / "assets")
        cfg = yaml.safe_load(bs.DEFAULT_CONFIG.read_text())
        cfg["table"] = copy.deepcopy(TABLE)
        cls.cfg_path = out / "cfg.yaml"
        cls.cfg_path.write_text(yaml.safe_dump(cfg))
        cls.xml, cls.cfg = bs.build(cls.cfg_path, out / "piperx_station.xml")
        cls.root = out / bc.ROOT_NAME
        cls.model = mujoco.MjModel.from_xml_path(str(cls.xml))
        cls.kin = yaml.safe_load((cls.root / "curobo" / bc.CFG_NAME).read_text())["robot_cfg"]["kinematics"]
        cls.urdf, fk = parse_urdf_tree(cls.root / bc.URDF_NAME)
        cls.fk = staticmethod(fk)
        cls.links = bc.describe(cls.model, cls.cfg, bs.MODELS / "assets")
        bc.fit(cls.links, bc.table_box(cls.cfg))

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def q_dict(self, ql, qr):
        return {**{f"left_joint{k + 1}": ql[k] for k in range(6)},
                **{f"right_joint{k + 1}": qr[k] for k in range(6)}}

    def test_names_match_yam_contract(self):
        revolute = [j.get("name") for j in self.urdf.findall("joint") if j.get("type") == "revolute"]
        names = [f"{s}_joint{k}" for s in ("left", "right") for k in range(1, 7)]
        self.assertEqual(revolute, names)
        self.assertEqual(self.kin["cspace"]["joint_names"], names)
        self.assertEqual([self.model.joint(i).name for i in (*range(6), *range(8, 14))], names)
        links = {l.get("name") for l in self.urdf.findall("link")}
        self.assertTrue({"base_link", "left_grasp", "right_grasp", "play_table"} <= links)
        self.assertEqual(self.kin["link_names"], ["left_grasp", "right_grasp"])
        self.assertTrue(set(self.kin["collision_link_names"]) <= links)
        self.assertEqual(len(self.kin["cspace"]["retract_config"]), 12)

    def test_urdf_grasp_equals_mujoco_grasp_site(self):
        data = mujoco.MjData(self.model)
        rng = np.random.default_rng(0)
        for _ in range(50):
            ql, qr = rng.uniform(Q_MIN, Q_MAX), rng.uniform(Q_MIN, Q_MAX)
            data.qpos[:6], data.qpos[8:14] = ql, qr
            mujoco.mj_kinematics(self.model, data)
            for side in ("left", "right"):
                T = self.fk(f"{side}_grasp", self.q_dict(ql, qr))
                site = data.site(f"{side}_grasp_site")
                np.testing.assert_allclose(T[:3, 3], site.xpos, atol=1e-6)
                np.testing.assert_allclose(T[:3, :3], site.xmat.reshape(3, 3), atol=1e-6)

    def test_urdf_limits_stay_inside_servo_limits(self):
        for j in self.urdf.findall("joint"):
            if j.get("type") != "revolute":
                continue
            k = int(j.get("name")[-1]) - 1
            lim = j.find("limit")
            self.assertGreater(float(lim.get("lower")), Q_MIN[k])
            self.assertLess(float(lim.get("upper")), Q_MAX[k])

    def test_spheres_cover_links(self):
        floor = bc.table_box(self.cfg)
        top = floor[0][2] + floor[1][2]
        T = bc.world_transforms(self.links)
        for name, link in self.links.items():
            if not link.plan:
                continue
            self.assertLessEqual(sp.uncovered(link.points, link.seg), 1e-6, name)
            if name.endswith("_arm"):
                R, p = T[name][:3, :3], T[name][:3, 3]
                z = link.points @ R[2] + p[2]
                self.assertLessEqual(sp.uncovered(link.points[z > top + 0.03], link.plan), 1e-6, name)
                lowest = min((R @ c + p)[2] - r for c, r in link.plan)
                self.assertGreaterEqual(lowest, top, f"{name} planning sphere dips into the table")
            else:
                self.assertLessEqual(sp.uncovered(link.points, link.plan), 1e-6, name)
                limit = bc.FINGER_R_MAX if "finger" in name else bc.PLAN_R_MAX
                self.assertLessEqual(max(r for _, r in link.plan), limit + 1e-9, name)

    def test_no_false_collision_at_home_and_hover(self):
        ignore = {(a, b) for a, bs_ in self.kin["self_collision_ignore"].items() for b in bs_}
        names = self.kin["collision_link_names"]
        spheres = {n: [(np.array(s["center"]), s["radius"]) for s in self.kin["collision_spheres"][n]]
                   for n in names}
        center, half = bc.table_box(self.cfg)
        for q in ({}, bc.hover_q(self.cfg)):
            T = {n: self.fk(n, q) for n in names}
            world = {n: sp.transform_spheres(spheres[n], T[n][:3, :3], T[n][:3, 3]) for n in names}
            for i, a in enumerate(names):
                for b in names[i + 1:]:
                    if (a, b) in ignore or (b, a) in ignore:
                        continue
                    self.assertFalse(bc._overlap(world[a], world[b]), f"{a} vs {b} at {q or 'home'}")
                for c, r in world[a]:
                    gap = np.abs(c - center) - half
                    inside = np.linalg.norm(np.maximum(gap, 0)) < r
                    self.assertFalse(inside, f"{a} touches the table at {q or 'home'}")

    def test_cross_arm_pairs_are_never_ignored(self):
        for a, bs_ in self.kin["self_collision_ignore"].items():
            for b in bs_:
                self.assertEqual(a.split("_")[0], b.split("_")[0], (a, b))

    def test_mujoco_contacts_only_between_arms_and_table(self):
        m = self.model
        group = {}
        for g in range(m.ngeom):
            if m.geom_contype[g] == 0 and m.geom_conaffinity[g] == 0:
                continue
            body = m.body(m.geom_bodyid[g]).name
            group.setdefault(body.split("_")[0] if body != "world" else "table", []).append(g)

        def touches(g1, g2):
            return bool((m.geom_contype[g1] & m.geom_conaffinity[g2]) or (m.geom_contype[g2] & m.geom_conaffinity[g1]))

        left, right, table = group["left"], group["right"], group["table"]
        bases = {m.body("left_arm").id, m.body("right_arm").id}
        for a in left:
            for b in right:
                both_bases = m.geom_bodyid[a] in bases and m.geom_bodyid[b] in bases
                self.assertEqual(touches(a, b), not both_bases)
        self.assertFalse(any(touches(a, b) for a in left for b in left))
        self.assertFalse(any(touches(a, b) for a in right for b in right))
        for g in left + right:
            self.assertEqual(touches(g, table[0]), m.geom_bodyid[g] not in bases)
        data = mujoco.MjData(m)
        for q in (np.zeros(6), np.radians([0, 70, -40, 0, 0, 0])):
            data.qpos[:6], data.qpos[8:14] = q, q
            mujoco.mj_forward(m, data)
            self.assertEqual(data.ncon, 0)
        # Reach down through the table: the validator must see it.
        data.qpos[:6] = [0.0, 2.44, -0.54, -1.38, 0.0, 0.0]
        mujoco.mj_forward(m, data)
        self.assertGreater(data.ncon, 0)

    def test_robot_cfg_has_yam_schema(self):
        if not ASPIRE_YAM_CFG.is_file():
            self.skipTest("ASPIRE checkout not present")
        yam = yaml.safe_load(ASPIRE_YAM_CFG.read_text())["robot_cfg"]["kinematics"]
        usd = {"use_usd_kinematics", "usd_path", "usd_robot_root", "isaac_usd_path", "usd_flip_joints",
               "usd_flip_joint_limits"}
        self.assertEqual(set(yam) - usd, set(self.kin))
        self.assertEqual(set(yam["cspace"]), set(self.kin["cspace"]))
        urdf = (self.root / "curobo" / self.kin["urdf_path"]).resolve()
        self.assertEqual(urdf, (self.root / bc.URDF_NAME).resolve())
        for mesh in self.urdf.iter("mesh"):
            self.assertTrue((self.root / mesh.get("filename")).is_file(), mesh.get("filename"))

    def test_committed_root_is_complete(self):
        root = bs.MODELS / bc.ROOT_NAME
        for rel in (bc.URDF_NAME, f"curobo/{bc.CFG_NAME}", f"curobo/{bc.SEG_NAME}",
                    "curobo/metrics_no_self_collision.yml", "assets/link1.stl"):
            self.assertTrue((root / rel).is_file(), rel)


if __name__ == "__main__":
    unittest.main()
