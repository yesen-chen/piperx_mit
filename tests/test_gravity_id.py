import unittest

import numpy as np

from piperx_mit.arm import Q_MAX, Q_MIN
from piperx_mit.gravity import Tool, arm_gravity, payload_regressor
from piperx_mit.gravity_id import collect_mit, feedback_sign, fit, pose_grid
from piperx_mit.sim import FakeRobot

CENTER = np.array([0.0, 1.2, -1.1, 0.0, 0.6, 0.0])
CAMERA = np.r_[0.11, 0.11 * np.array([0.035, 0.0, 0.05])]


def synth(poses, theta, noise=0.0, seed=0, bias=0.0):
    rng = np.random.default_rng(seed)
    return np.array([arm_gravity(q) + payload_regressor(q) @ theta + rng.normal(0, noise, 6) + bias
                     for q in poses])


class GravityIdTest(unittest.TestCase):
    def test_pose_grid_inside_limits(self):
        poses = pose_grid(CENTER)
        self.assertGreaterEqual(len(poses), 12)
        for p in poses:
            self.assertTrue(np.all(p > Q_MIN) and np.all(p < Q_MAX))
        np.testing.assert_allclose(poses[0], CENTER)

    def test_noise_free_recovers_exact_payload(self):
        theta, *_ = fit(pose_grid(CENTER), synth(pose_grid(CENTER), CAMERA))
        np.testing.assert_allclose(theta, CAMERA, atol=1e-9)

    def test_noisy_fit_predicts_torque_on_unseen_poses(self):
        poses = pose_grid(CENTER)
        rng = np.random.default_rng(42)
        unseen = [CENTER + rng.uniform(-1, 1, 6) * [0, 0.25, 0.3, 0.6, 0.5, 1.5] for _ in range(50)]
        true = Tool(payload=CAMERA)
        for seed in range(10):
            tau = synth(poses, CAMERA, noise=0.02, seed=seed, bias=np.array([0, .05, -.05, .03, .02, .01]))
            theta, rms_cad, rms_fit, _ = fit(poses, tau)
            self.assertAlmostEqual(theta[0], CAMERA[0], delta=0.02)
            est = Tool(payload=theta)
            err = np.array([est.gravity(q) - true.gravity(q) for q in unseen])
            self.assertLess(np.abs(err).max(), 0.06)
            self.assertLess(rms_fit[1:].max(), 0.08)

    def test_cad_only_data_gives_zero_payload(self):
        theta, *_ = fit(pose_grid(CENTER), synth(pose_grid(CENTER), np.zeros(4)))
        np.testing.assert_allclose(theta, 0.0, atol=1e-9)

    def test_feedback_sign_detects_flipped_joints(self):
        poses = pose_grid(CENTER)
        tau = synth(poses, np.zeros(4)) * np.array([1, 1, 1, -1, -1, 1])
        sign = feedback_sign(poses, tau)
        self.assertEqual(sign[1], 1)
        self.assertEqual(sign[2], 1)
        for j in (3, 4):
            if np.ptp([arm_gravity(q)[j] for q in poses]) > 0.3:
                self.assertEqual(sign[j], -1)

    def test_end_to_end_mit_identification_on_simulator(self):
        robot = FakeRobot(q0=CENTER, true_payload=CAMERA)
        try:
            poses = pose_grid(CENTER, span=0.5)[:6]
            data = collect_mit(robot, robot.init_effector(None), poses, Tool())
        finally:
            robot.disconnect()
        qs = np.array([d[0] for d in data])
        need = np.array([d[1] for d in data])
        theta, rms_cad, rms_fit, _ = fit(qs, need)
        self.assertAlmostEqual(theta[0], CAMERA[0], delta=0.03)
        self.assertLess(rms_fit[1:].max(), rms_cad[1:].max())
        self.assertEqual(robot.mode, "j")


if __name__ == "__main__":
    unittest.main()
