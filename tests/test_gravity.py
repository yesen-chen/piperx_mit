import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

from piperx_mit.gravity import G, Tcp, Tool, arm_gravity, forward, payload_regressor

LO = np.array([-2.6, 0.05, -2.9, -1.5, -1.5, -3.1])
HI = np.array([2.6, 3.1, -0.05, 1.5, 1.5, 3.1])
OLD = Path(__file__).resolve().parents[2] / "piperx_control"


class GravityTest(unittest.TestCase):
    def test_matches_old_piperx_control_model(self):
        sys.path.insert(0, str(OLD))
        try:
            from piperx_control.model import demo_model
        except ImportError:
            self.skipTest("piperx_control not available")
        finally:
            sys.path.remove(str(OLD))
        model = demo_model()
        rng = np.random.default_rng(0)
        for _ in range(100):
            q, o = rng.uniform(LO, HI), rng.uniform(0, 0.1)
            np.testing.assert_allclose(arm_gravity(q, o), model.gravity(tuple(q.tolist()), o), atol=1e-10)

    def test_payload_regressor_is_point_mass_torque(self):
        rng = np.random.default_rng(1)
        for _ in range(20):
            q = rng.uniform(LO, HI)
            m, c = 0.2, rng.uniform(-0.05, 0.1, 3)
            pivots, axes, frames = forward(q)
            R6, p6 = frames[5]
            point = p6 + R6 @ c
            expect = [m * G * (a[0] * (point - p)[1] - a[1] * (point - p)[0]) for p, a in zip(pivots, axes)]
            np.testing.assert_allclose(payload_regressor(q) @ np.r_[m, m * c], expect, atol=1e-12)

    def test_tool_roundtrip(self):
        tool = Tool(name="t", payload=np.array([0.1, 0.003, -0.001, 0.006]),
                    scale=np.array([1, 1.1, 0.95, 1, 1, 1.0]), feedback_sign=np.array([1, 1, 1, -1, -1, 1.0]),
                    tcp=Tcp(xyz=[0.001, 0, 0.15], rpy_deg=[0, 0, 90], gripper_max_m=0.07, source="measured"))
        with tempfile.TemporaryDirectory() as d:
            back = Tool.load(tool.save(Path(d) / "t.json"))
        self.assertEqual(back.tcp.to_dict(), tool.tcp.to_dict())
        np.testing.assert_allclose(back.payload, tool.payload, atol=1e-6)
        np.testing.assert_allclose(back.scale, tool.scale, atol=1e-4)
        q = np.array([0.1, 1.0, -1.2, 0.3, 0.4, 0.5])
        np.testing.assert_allclose(back.gravity(q), tool.gravity(q), atol=1e-5)

    def test_default_tool_is_cad(self):
        q = np.array([0.0, 1.2, -1.0, 0.0, 0.5, 0.0])
        np.testing.assert_allclose(Tool().gravity(q), arm_gravity(q))


if __name__ == "__main__":
    unittest.main()
