import argparse
import contextlib
import io
import socket
import time
import unittest
from unittest import mock

import numpy as np

from piperx_mit import client_check
from piperx_mit.arm import PiperXMIT
from piperx_mit.server import PIPER_KD, PIPER_KP, PiperXFollower
from piperx_mit.side import SIDES, add_side_args, resolve_side
from piperx_mit.sim import FakeRobot


def _parse(argv, **kw):
    ap = argparse.ArgumentParser()
    add_side_args(ap, **kw)
    return ap.parse_args(argv)


class SidePresetTest(unittest.TestCase):
    def test_no_side_keeps_single_arm_defaults(self):
        a = resolve_side(_parse([], port=True))
        self.assertEqual((a.channel, a.port, a.tool), ("can0", 11333, "gripper"))

    def test_side_fills_channel_port_tool(self):
        left = resolve_side(_parse(["--side", "left"], port=True))
        right = resolve_side(_parse(["--side", "right"], port=True))
        self.assertEqual((left.channel, left.port, left.tool), ("can_left", 11333, "gripper_d405_left"))
        self.assertEqual((right.channel, right.port, right.tool), ("can_right", 11334, "gripper_d405_right"))

    def test_explicit_args_override_preset(self):
        a = resolve_side(_parse(["--side", "right", "--channel", "can1", "--port", "12000",
                                 "--tool", "gripper"], port=True))
        self.assertEqual((a.channel, a.port, a.tool), ("can1", 12000, "gripper"))

    def test_tool_required_without_side(self):
        with self.assertRaises(SystemExit):
            resolve_side(_parse([]), tool_required=True)

    def test_ports_match_enpire(self):
        self.assertEqual(SIDES["left"]["port"], 11333)
        self.assertEqual(SIDES["right"]["port"], 11334)


def _free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class DualServerTest(unittest.TestCase):
    def setUp(self):
        self.arms = {}
        for side in ("left", "right"):
            robot = FakeRobot()
            gripper = robot.init_effector(None)
            servo = PiperXMIT(robot, gripper, kp=PIPER_KP, kd=PIPER_KD)
            servo.start()
            port = _free_port()
            server = PiperXFollower(robot, gripper, servo).make_server(port)
            server.start(block=False)
            self.arms[side] = dict(robot=robot, servo=servo, server=server, port=port)

    def tearDown(self):
        for a in self.arms.values():
            a["server"].close(timeout=1.0)
            a["servo"].stop()
            a["robot"].disconnect()

    def test_one_side_trip_leaves_other_running(self):
        self.arms["right"]["robot"].enabled = False
        time.sleep(0.1)
        self.assertFalse(self.arms["right"]["servo"].running)
        self.assertEqual(self.arms["right"]["robot"].mode, "j")
        self.assertTrue(self.arms["left"]["servo"].running)
        self.assertEqual(self.arms["left"]["robot"].mode, "mit")

    def test_client_check_both_drives_each_side_without_cross_talk(self):
        ports = {s: dict(SIDES[s], port=a["port"]) for s, a in self.arms.items()}
        q_left0 = self.arms["left"]["robot"].q.copy()
        out = io.StringIO()
        with mock.patch.object(client_check, "SIDES", ports), contextlib.redirect_stdout(out):
            client_check.main(["--both", "--joint", "1", "--amp-deg", "3", "--period", "1.0",
                               "--duration", "0.6"])
        text = out.getvalue()
        self.assertIn("driving left + right", text)
        self.assertEqual(text.count("idle hold"), 2)
        self.assertEqual(text.count("tracking"), 4)
        self.assertLess(np.abs(self.arms["left"]["robot"].q - q_left0).max(), np.radians(1.0))


if __name__ == "__main__":
    unittest.main()
