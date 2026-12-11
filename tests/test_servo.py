import time
import unittest

import numpy as np

from piperx_mit.arm import Limits, PiperXMIT
from piperx_mit.gravity import Tool
from piperx_mit.sim import FakeRobot

KP = [10, 20, 15, 6, 4, 3]
KD = [0.5, 1.0, 0.8, 0.3, 0.3, 0.2]


def run_servo(robot, seconds, **kw):
    servo = PiperXMIT(robot, robot.init_effector(None), kp=kw.pop("kp", KP), kd=kw.pop("kd", KD), **kw)
    servo.start()
    time.sleep(seconds)
    return servo


class ServoTest(unittest.TestCase):
    def setUp(self):
        self.robot = FakeRobot()

    def tearDown(self):
        self.robot.disconnect()

    def test_holds_entry_pose_with_gravity_ff(self):
        q0 = self.robot.q.copy()
        servo = run_servo(self.robot, 1.0)
        self.assertTrue(servo.running, servo.trip_reason)
        self.assertLess(np.abs(self.robot.q - q0).max(), np.radians(0.5))
        servo.stop()
        self.assertEqual(self.robot.mode, "j")
        np.testing.assert_allclose(self.robot.q_hold, servo.exit_q)

    def test_float_mode_hovers_when_model_is_right(self):
        q0 = self.robot.q.copy()
        servo = run_servo(self.robot, 1.5, kp=[0.5] * 6, kd=[1.0, 1.5, 1.2, 0.5, 0.5, 0.3])
        self.assertLess(np.abs(self.robot.q - q0).max(), np.radians(2.0))
        servo.stop()

    def test_sparse_targets_are_interpolated_at_servo_rate(self):
        servo = run_servo(self.robot, 0.1, ramp_s=0)
        q0 = servo.goal.copy()
        delta = 0.01
        i0 = len(servo.log)
        servo.set_target(q0 + np.array([0, 0, 0, 0, 0, delta]))
        time.sleep(0.12)
        rows = list(servo.log)[i0:]
        qcmd = np.array([r["q_cmd"][5] for r in rows])
        self.assertGreater(len(qcmd), 6)
        # A 0.01 rad / 30 Hz step must be spread across servo ticks, not one slew.
        self.assertLess(np.abs(np.diff(qcmd)).max(), 0.004)
        self.assertLess(abs(qcmd[-1] - (q0[5] + delta)), 0.002)
        servo.stop()

    def test_float_then_stiff_target_is_bumpless(self):
        # ENPIRE connects with pos=0, kp=kd=0 (float), then resets with the
        # measured pose and full gains. The zero position must not be tracked.
        robot = FakeRobot(q0=(0.0, 1.2, -1.0, 0.8, 0.5, 0.6))
        kp, kd = [20, 22, 16, 10, 6, 4], [1.0, 0.8, 0.6, 0.4, 0.3, 0.2]
        try:
            servo = run_servo(robot, 0.6, kp=kp, kd=kd)
            servo.set_target(np.zeros(6), np.zeros(6), np.zeros(6))
            time.sleep(0.5)
            np.testing.assert_allclose(servo._q_cmd, robot.q, atol=0.01)
            q_float = robot.q.copy()
            peak = 0.0
            for _ in range(30):
                servo.set_target(q_float, kp, kd)
                time.sleep(1 / 30)
                peak = max(peak, np.abs(servo.dq_fd).max())
            self.assertTrue(servo.running, servo.trip_reason)
            self.assertLess(peak, 0.5)
            self.assertLess(np.abs(robot.q - q_float).max(), np.radians(3.0))
            servo.stop()
        finally:
            robot.disconnect()

    def test_tracks_target_with_slew_limit(self):
        servo = run_servo(self.robot, 0.3, limits=Limits(max_joint_vel=0.5))
        goal = self.robot.q + np.array([0, 0, 0, 0, 0, 0.3])
        servo.set_target(goal)
        time.sleep(0.3)
        self.assertLess(servo._q_cmd[5] - (goal[5] - 0.3), 0.5 * 0.3 + 0.02)
        time.sleep(1.5)
        self.assertLess(abs(self.robot.q[5] - goal[5]), np.radians(1.0))
        servo.stop()

    def test_overspeed_trips_to_movej_hold_without_disable(self):
        servo = run_servo(self.robot, 0.3, limits=Limits(dq_trip=0.5))
        self.robot.external[1] = -25.0
        time.sleep(0.5)
        self.assertFalse(servo.running)
        self.assertIn("speed", servo.trip_reason)
        self.assertEqual(self.robot.mode, "j")
        self.assertEqual(self.robot.disable_calls, 0)

    def test_joint_disable_trips(self):
        servo = run_servo(self.robot, 0.2)
        self.robot.enabled = False
        time.sleep(0.1)
        self.assertFalse(servo.running)
        self.assertIn("disabled", servo.trip_reason)

    def test_pause_tx_stops_frames(self):
        servo = run_servo(self.robot, 0.3)
        i0 = len(servo.log)
        servo.pause_tx(0.1)
        time.sleep(0.3)
        sent = [r["sent"] for r in list(servo.log)[i0:]]
        self.assertIn(False, sent)
        self.assertTrue(sent[-1])
        servo.stop()

    def test_spring_saturation_bounds_pd_torque(self):
        lim = Limits(tau_pd_max=np.full(6, 1.0))
        servo = run_servo(self.robot, 0.8, limits=lim)
        servo.set_target(self.robot.q + np.array([0, 0, 0, 0, 0, 1.0]))
        time.sleep(0.2)
        r = servo.log[-1]
        pd = r["kp"] * (r["p_des"] - r["q"])
        self.assertLessEqual(np.abs(pd).max(), 1.0 + 1e-9)
        servo.stop()

    def test_starts_from_v188_ended_teaching_owner(self):
        self.robot.ctrl_mode = 2
        self.robot.teach_status = 2
        servo = run_servo(self.robot, 0.2)
        self.assertTrue(servo.running, servo.trip_reason)
        servo.stop()
        self.assertEqual(self.robot.disable_calls, 0)

    def test_refuses_active_drag_teaching(self):
        self.robot.ctrl_mode = 2
        self.robot.teach_status = 1
        servo = PiperXMIT(self.robot, self.robot.init_effector(None), kp=KP, kd=KD)
        with self.assertRaisesRegex(RuntimeError, "actively teaching"):
            servo.start()

    def test_wrong_payload_sags_identified_one_does_not(self):
        payload = np.r_[0.15, 0.15 * np.array([0.03, 0.0, 0.07])]
        for tool, should_hold in ((Tool(), False), (Tool(payload=payload), True)):
            robot = FakeRobot(true_payload=payload)
            q0 = robot.q.copy()
            servo = PiperXMIT(robot, robot.init_effector(None), tool=tool, kp=[0.5] * 6,
                              kd=[1.0, 1.5, 1.2, 0.5, 0.5, 0.3])
            servo.start()
            time.sleep(1.5)
            moved = np.abs(robot.q - q0).max()
            servo.stop()
            robot.disconnect()
            if should_hold:
                self.assertLess(moved, np.radians(2.0))
            else:
                self.assertGreater(moved, np.radians(3.0))


if __name__ == "__main__":
    unittest.main()
