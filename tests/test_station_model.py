import copy
import unittest

import numpy as np

try:
    import mink
    import mujoco
    from piperx_mit import build_station as bs
except ImportError as e:  # model tooling is optional for the servo itself
    raise unittest.SkipTest(f"mujoco/mink/yaml not installed: {e}")

from piperx_mit.arm import Q_MAX, Q_MIN
from piperx_mit.gravity import Tcp, _axis_angle, _rpy, forward

LO = Q_MIN + 0.2
HI = Q_MAX - 0.2


def compile_cfg(cfg):
    model = bs.build_spec(cfg).compile()
    return model, mujoco.MjData(model)


def site_pose(model, data, name):
    s = model.site(name).id
    return data.site_xmat[s].reshape(3, 3).copy(), data.site_xpos[s].copy()


def set_arms(model, data, ql, qr):
    data.qpos[:] = 0
    data.qpos[0:6], data.qpos[8:14] = ql, qr
    mujoco.mj_kinematics(model, data)


def base_frame(scfg):
    return _rpy(*np.radians(scfg["base_rpy_deg"])), np.array(scfg["base_xyz"])


def urdf_flange(joints, q):
    R, p = np.eye(3), np.zeros(3)
    for j, qi in zip(joints, q):
        p = p + R @ np.array(j["xyz"])
        R = R @ _rpy(*j["rpy"]) @ _axis_angle(j["axis"], qi)
    return R, p


def rot_err(Ra, Rb):
    return np.degrees(np.arccos(np.clip((np.trace(Ra.T @ Rb) - 1) / 2, -1, 1)))


class StationModelTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg = bs.load_config()
        cls.cfg["left"]["base_rpy_deg"] = [0.0, 0.0, 12.0]
        cls.cfg["right"]["base_xyz"] = [0.25, -0.43, 0.74]
        cls.model, cls.data = compile_cfg(cls.cfg)
        cls.links, cls.joints = bs.parse_urdf()
        cls.rng = np.random.default_rng(0)

    def test_yam_naming_and_qpos_layout(self):
        m = self.model
        self.assertEqual((m.nq, m.nv, m.nu), (16, 16, 14))
        for side, start in (("left", 0), ("right", 8)):
            m.body(f"{side}_arm")
            for k in range(6):
                self.assertEqual(m.joint(f"{side}_joint{k + 1}").qposadr[0], start + k)
            self.assertEqual(m.joint(f"{side}_left_finger").qposadr[0], start + 6)
            self.assertEqual(m.joint(f"{side}_right_finger").qposadr[0], start + 7)
            for site in ("flange_site", "tcp_site", "grasp_site"):
                m.site(f"{side}_{site}")
            m.body(f"{side}_tcp")
            names = [m.actuator(i).name for i in range(m.nu) if m.actuator(i).name.startswith(f"{side}_")]
            self.assertEqual(names, [f"{side}_joint{k}" for k in range(1, 7)] + [f"{side}_gripper"])
            ids = [m.actuator(n).id for n in names]
            np.testing.assert_allclose(m.actuator_ctrlrange[ids[:6]], np.c_[Q_MIN, Q_MAX])
        m.camera("left_camera_d405")
        m.camera("top_camera_d405")
        self.assertEqual(m.neq, 2)

    def test_fingers_are_coupled(self):
        m = self.model
        for i, side in enumerate(("left", "right")):
            self.assertEqual(m.joint(m.eq_obj1id[i]).name, f"{side}_left_finger")
            self.assertEqual(m.joint(m.eq_obj2id[i]).name, f"{side}_right_finger")
            np.testing.assert_allclose(m.eq_data[i, :5], [0, -1, 0, 0, 0])

    def test_flange_site_matches_urdf_chain_and_base_pose(self):
        for _ in range(50):
            ql, qr = self.rng.uniform(LO, HI), self.rng.uniform(LO, HI)
            set_arms(self.model, self.data, ql, qr)
            for side, q in (("left", ql), ("right", qr)):
                Rb, pb = base_frame(self.cfg[side])
                R6, p6 = urdf_flange(self.joints, q)
                R, p = site_pose(self.model, self.data, f"{side}_flange_site")
                np.testing.assert_allclose(p, pb + Rb @ p6, atol=1e-6)
                np.testing.assert_allclose(R, Rb @ R6, atol=1e-6)

    def test_flange_site_close_to_gravity_model(self):
        # gravity.py uses the older piper_ros link lengths; same frames, ~mm apart.
        worst_p = worst_r = 0.0
        for _ in range(200):
            q = self.rng.uniform(LO, HI)
            set_arms(self.model, self.data, q, q)
            Rb, pb = base_frame(self.cfg["left"])
            R6, p6 = forward(q)[2][5]
            R, p = site_pose(self.model, self.data, "left_flange_site")
            worst_p = max(worst_p, np.linalg.norm(p - (pb + Rb @ p6)))
            worst_r = max(worst_r, rot_err(R, Rb @ R6))
        self.assertLess(worst_p, 0.004)
        self.assertLess(worst_r, 1.0)

    def test_grasp_site_is_flange_times_tcp(self):
        cfg = copy.deepcopy(self.cfg)
        tool = copy.deepcopy(cfg["right"]["tool_obj"])
        tool.tcp = Tcp(xyz=[0.01, -0.02, 0.15], rpy_deg=[10, -20, 30], source="measured")
        cfg["right"]["tool_obj"] = tool
        model, data = compile_cfg(cfg)
        Rt, pt = tool.tcp.frame
        for _ in range(20):
            q = self.rng.uniform(LO, HI)
            set_arms(model, data, q, q)
            Rf, pf = site_pose(model, data, "right_flange_site")
            Rg, pg = site_pose(model, data, "right_grasp_site")
            Rs, ps = site_pose(model, data, "right_tcp_site")
            np.testing.assert_allclose(pg, pf + Rf @ pt, atol=1e-9)
            np.testing.assert_allclose(Rg, Rf @ Rt, atol=1e-9)
            np.testing.assert_allclose(ps, pf, atol=1e-9)
            np.testing.assert_allclose(Rs, Rg, atol=1e-9)

    def test_tool_without_tcp_is_flange(self):
        tcp = Tcp.from_dict(None)
        self.assertEqual(tcp.label, "flange")
        np.testing.assert_allclose(tcp.xyz, 0)

    def test_mink_fk_ik_roundtrip(self):
        cfg = mink.Configuration(self.model)
        tasks = [mink.FrameTask(f"{s}_grasp_site", "site", position_cost=1.0, orientation_cost=1.0,
                                lm_damping=1.0) for s in ("left", "right")]
        lo, hi = LO.copy(), HI.copy()
        lo[4], hi[4] = 0.3, 1.2  # keep away from the J5=0 wrist singularity
        for _ in range(10):
            ql, qr = self.rng.uniform(lo, hi), self.rng.uniform(lo, hi)
            q = np.zeros(self.model.nq)
            q[0:6], q[8:14] = ql, qr
            cfg.update(q)
            for t, s in zip(tasks, ("left", "right")):
                t.set_target(cfg.get_transform_frame_to_world(f"{s}_grasp_site", "site"))
            seed = q.copy()
            seed[0:6] += self.rng.uniform(-0.1, 0.1, 6)
            seed[8:14] += self.rng.uniform(-0.1, 0.1, 6)
            cfg.update(seed)
            for _ in range(200):
                cfg.integrate_inplace(mink.solve_ik(cfg, tasks, 0.01, "daqp", 1e-3), 0.01)
                if all(np.linalg.norm(t.compute_error(cfg)) < 1e-6 for t in tasks):
                    break
            np.testing.assert_allclose(cfg.q[0:6], ql, atol=1e-3)
            np.testing.assert_allclose(cfg.q[8:14], qr, atol=1e-3)

    def test_rebuild_with_other_tool_changes_only_tcp(self):
        cfg = copy.deepcopy(self.cfg)
        tool = copy.deepcopy(cfg["left"]["tool_obj"])
        tool.tcp = Tcp(xyz=[0, 0, 0.2], rpy_deg=[0, 0, 90], gripper_max_m=tool.tcp.gripper_max_m,
                       source="measured")
        cfg["left"]["tool_obj"] = tool
        other, _ = compile_cfg(cfg)
        m = self.model
        tcp_body = m.body("left_tcp").id
        mask = np.ones(m.nbody, bool)
        mask[tcp_body] = False
        np.testing.assert_array_equal(other.body_pos[mask], m.body_pos[mask])
        np.testing.assert_array_equal(other.body_quat[mask], m.body_quat[mask])
        np.testing.assert_array_equal(other.jnt_range, m.jnt_range)
        np.testing.assert_array_equal(other.actuator_ctrlrange, m.actuator_ctrlrange)
        changed = [m.site(i).name for i in range(m.nsite)
                   if not np.array_equal(other.site_pos[i], m.site_pos[i])]
        self.assertEqual(changed, ["left_grasp_site"])
        self.assertFalse(np.array_equal(other.body_quat[tcp_body], m.body_quat[tcp_body]))

    def test_fk_check_matches_firmware_convention(self):
        from types import SimpleNamespace
        from piperx_mit import fk_check

        joints = self.joints

        class StubArm:
            q = np.radians([10, 70, -50, 20, 40, -30])

            def get_joint_angles(self):
                return SimpleNamespace(msg=self.q.tolist())

            def get_flange_pose(self):
                R, p = urdf_flange(joints, self.q)
                return SimpleNamespace(msg=list(p) + list(np.radians(fk_check.rpy_deg(R))))

        fk = fk_check.StationFK(bs.DEFAULT_OUT)
        self.assertEqual(set(fk.labels), {"left", "right"})
        q, fp = fk_check.read_fw(StubArm(), 3)
        Rm, pm = fk.frames("right", q)["flange_base"]
        np.testing.assert_allclose(pm, fp[:3], atol=1e-6)
        self.assertLess(fk_check.rot_err_deg(Rm, _rpy(*fp[3:])), 1e-4)

    def test_generated_file_loads(self):
        model = mujoco.MjModel.from_xml_path(str(bs.DEFAULT_OUT))
        self.assertEqual(model.nq, 16)
        text = bs.DEFAULT_OUT.read_text()
        self.assertIn("grasp_site=", text.split("-->")[0])


if __name__ == "__main__":
    unittest.main()
