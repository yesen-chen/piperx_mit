"""ENPIRE 0002 switches (delta-EE seed source, right fixture Z re-anchor) on the PiperX station.

Runs ENPIRE's own YamSimEnv, so it checks the code collection and policy use.
Skipped when the ENPIRE checkout, its dependencies or the 0002 patch are missing.
"""

import json
import os
import sys
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

REPO = Path(__file__).resolve().parents[1]
ENPIRE = REPO.parent / "third_party" / "ENPIRE"
MODEL = REPO / "models" / "piperx_station.xml"
POSES = REPO / "models" / "piperx_poses.json"
IDENTITY = np.array([1, 0, 0, 0, 1, 0], np.float32)

os.environ.setdefault("YAM_STATION_CALIBRATED_XML_PATH", str(MODEL))
os.environ.setdefault("ENPIRE_ROBOT_POSES_JSON", str(POSES))
sys.path.insert(0, str(ENPIRE))
try:
    from enpire.env.forge.robot.yam.yam_sim_env import YamSimEnv
    SKIP = None if hasattr(YamSimEnv, "_seed_delta_ee_after_reset") else "ENPIRE 0002 patch not applied"
except Exception as exc:  # noqa: BLE001
    SKIP = f"ENPIRE not importable: {exc!r}"


def hover_target():
    hover = json.loads(POSES.read_text())["HOVER_JOINT_POSE"]
    return {k: np.asarray(v, np.float32) for k, v in hover.items()}


def new_env():
    return YamSimEnv(control_mode="delta_ee_pose", enable_cameras=False, enabled_camera_names=())


def make_env(**switches):
    with mock.patch.dict(os.environ, switches):
        env = new_env()
    target = hover_target()
    obs, _ = env.reset(options={"target_joint_position": target})
    return env, target, obs


def delta_action(right_dz):
    return {"left_ee_pos": np.zeros(3, np.float32), "left_ee_rot6d": IDENTITY.copy(),
            "left_gripper_pos": np.zeros(1, np.float32),
            "right_ee_pos": np.array([0, 0, right_dz], np.float32), "right_ee_rot6d": IDENTITY.copy(),
            "right_gripper_pos": np.zeros(1, np.float32)}


@unittest.skipIf(SKIP, SKIP)
class EnpireSwitchTest(unittest.TestCase):
    def sagged(self, target):
        obs = {k: v.copy() for k, v in target.items()}
        for s in ("left", "right"):
            obs[f"{s}_joint_pos"][1] -= 0.05
        return obs

    def fk(self, env, joints):
        lp, _, rp, _ = env._kinematics.forward_kinematics(
            np.asarray(joints["left_joint_pos"], float), np.asarray(joints["right_joint_pos"], float))
        return {"left": np.asarray(lp), "right": np.asarray(rp)}

    def test_command_seed_ignores_sagged_measurement(self):
        env, target, _ = make_env(ENPIRE_DELTA_EE_SEED="command")
        try:
            sag = self.sagged(target)
            env._seed_delta_ee_after_reset(sag, target)
            want, sagged = self.fk(env, target), self.fk(env, sag)
            for s in ("left", "right"):
                self.assertGreater(np.linalg.norm(want[s] - sagged[s]), 0.005)
                np.testing.assert_allclose(env.last_commanded_ee_pose[s]["pos"], want[s], atol=1e-5)
                np.testing.assert_array_equal(env._last_delta_ee_pos[s], np.zeros(3))
        finally:
            env.close()

    def test_measured_seed_is_yam_default(self):
        env, target, _ = make_env(ENPIRE_DELTA_EE_SEED="")
        try:
            sag = self.sagged(target)
            env._seed_delta_ee_after_reset(sag, target)
            got = self.fk(env, sag)
            for s in ("left", "right"):
                np.testing.assert_allclose(env.last_commanded_ee_pose[s]["pos"], got[s], atol=1e-5)
        finally:
            env.close()

    def _right_z_after_reversal(self, env, obs):
        observed_z = float(obs["right_ee_pos"][2])
        cmd_z = observed_z + 0.012  # command above the (sagged) measurement
        env.last_commanded_ee_pose["right"]["pos"][2] = cmd_z
        env._last_delta_ee_pos["right"] = np.array([0, 0, -0.001], np.float32)
        out = env._convert_from_delta_ee_to_cartesian(delta_action(0.002))
        return float(out["right_ee_pos"][2]), cmd_z, observed_z

    def test_reanchor_off_keeps_command_z(self):
        env, _, obs = make_env(ENPIRE_RIGHT_FIXTURE_Z_REANCHOR="0")
        try:
            z, cmd_z, _ = self._right_z_after_reversal(env, obs)
            self.assertAlmostEqual(z, cmd_z + 0.002, places=5)
        finally:
            env.close()

    def test_reanchor_on_by_default_snaps_to_measured(self):
        env, _, obs = make_env(ENPIRE_RIGHT_FIXTURE_Z_REANCHOR="")
        try:
            z, _, observed_z = self._right_z_after_reversal(env, obs)
            self.assertAlmostEqual(z, observed_z + 0.002, places=5)
        finally:
            env.close()

    def test_bad_switch_value_is_rejected(self):
        with mock.patch.dict(os.environ, {"ENPIRE_DELTA_EE_SEED": "fk"}):
            with self.assertRaisesRegex(ValueError, "ENPIRE_DELTA_EE_SEED"):
                new_env()


if __name__ == "__main__":
    unittest.main()
