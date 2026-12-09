import socket
import time
import unittest

import numpy as np

from piperx_mit.arm import PiperXMIT
from piperx_mit.server import PIPER_KD, PIPER_KP, YAM_KD, YAM_KP, PiperXFollower
from piperx_mit.sim import FakeRobot


def make_follower():
    robot = FakeRobot()
    gripper = robot.init_effector(None)
    servo = PiperXMIT(robot, gripper, kp=PIPER_KP, kd=PIPER_KD)
    servo.start()
    return robot, gripper, servo, PiperXFollower(robot, gripper, servo)


class FollowerTest(unittest.TestCase):
    def setUp(self):
        self.robot, self.gripper, self.servo, self.f = make_follower()

    def tearDown(self):
        self.servo.stop()
        self.robot.disconnect()

    def test_observation_shapes_match_yam(self):
        time.sleep(0.1)
        obs = self.f.get_observations()
        self.assertEqual(obs["joint_pos"].shape, (6,))
        self.assertEqual(obs["gripper_pos"].shape, (1,))
        for k in ("joint_vel", "joint_eff", "gravity_comp", "force_feedback_torque"):
            self.assertEqual(obs[k].shape, (7,), k)
        self.assertEqual(self.f.get_joint_pos().shape, (7,))
        self.assertEqual(self.f.get_motor_temperatures().shape, (7,))
        self.assertAlmostEqual(obs["gripper_pos"][0], 0.5)

    def test_yam_gains_map_to_piper_defaults_and_track(self):
        goal = self.robot.q + np.array([0.2, 0, 0, 0, 0, 0.2])
        self.f.command_joint_state({"pos": np.r_[goal, 0.8], "kp": np.r_[YAM_KP, 20.0],
                                    "kd": np.r_[YAM_KD, 0.5]})
        np.testing.assert_allclose(self.servo.kp, PIPER_KP)
        np.testing.assert_allclose(self.servo.kd, PIPER_KD)
        self.assertAlmostEqual(self.gripper.width, 0.08)
        time.sleep(1.0)
        self.assertLess(np.abs(self.robot.q - goal).max(), np.radians(1.0))

    def test_zero_gains_float(self):
        self.f.command_joint_state({"pos": np.zeros(7), "kp": np.zeros(7), "kd": np.zeros(7)})
        np.testing.assert_allclose(self.servo.kp, 0.0)
        self.assertTrue(self.servo.running)

    def test_rejects_out_of_limit_and_nan(self):
        bad = np.r_[self.robot.q, 0.5]
        bad[1] = -0.5
        with self.assertRaises(ValueError):
            self.f.command_joint_pos(bad)
        bad[1] = np.nan
        with self.assertRaises(ValueError):
            self.f.command_joint_pos(bad)

    def test_commands_rejected_after_trip_but_observations_work(self):
        self.robot.enabled = False
        time.sleep(0.1)
        self.robot.enabled = True
        self.assertFalse(self.servo.running)
        self.assertEqual(self.robot.mode, "j")
        with self.assertRaises(RuntimeError):
            self.f.command_joint_pos(np.r_[self.robot.q, 0.5])
        self.assertEqual(self.f.get_observations()["joint_pos"].shape, (6,))
        self.assertEqual(self.robot.disable_calls, 0)


class PortalTest(unittest.TestCase):
    def test_enpire_client_round_trip(self):
        import portal

        robot, gripper, servo, f = make_follower()
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        server = f.make_server(port)
        server.start(block=False)
        client = portal.Client(f"127.0.0.1:{port}")
        try:
            q = client.get_joint_pos().result()
            self.assertEqual(len(q), 7)
            goal = np.asarray(q, float) + np.r_[0.1, 0, 0, 0, 0, 0, 0]
            client.command_joint_state({"pos": goal, "kp": np.r_[YAM_KP, 0], "kd": np.r_[YAM_KD, 0]}).result()
            time.sleep(0.8)
            obs = client.get_observations().result()
            self.assertLess(abs(obs["joint_pos"][0] - goal[0]), np.radians(1.0))
            self.assertTrue(client.get_health().result()["running"])
        finally:
            client.close()
            server.close(timeout=1.0)
            servo.stop()
            robot.disconnect()


if __name__ == "__main__":
    unittest.main()
