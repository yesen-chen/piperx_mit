"""Minimal stand-in for the pyAgxArm PIPER_X driver, for offline tests.

Rigid joints with diagonal inertia, viscous + Coulomb friction, and a "true"
gravity that may differ from the controller's model (scale, payload).
MOVE J is an ideal stiff servo; MIT applies kp/kd/t_ff like the firmware.
"""

import threading
import time
from types import SimpleNamespace as NS

import numpy as np

from .gravity import arm_gravity, payload_regressor

INERTIA = np.array([0.05, 0.12, 0.05, 0.01, 0.01, 0.005])


class FakeRobot:
    def __init__(self, q0=(0.0, 1.2, -1.0, 0.0, 0.5, 0.0), *, true_scale=None,
                 true_payload=None, feedback_sign=None, friction=0.05, rate_hz=1000.0,
                 mit_timeout_s=None):
        self.q = np.array(q0, float)
        self.dq = np.zeros(6)
        self.true_scale = np.ones(6) if true_scale is None else np.asarray(true_scale, float)
        self.true_payload = np.zeros(4) if true_payload is None else np.asarray(true_payload, float)
        self.fb_sign = np.ones(6) if feedback_sign is None else np.asarray(feedback_sign, float)
        self.friction = friction
        self.mit_timeout_s = mit_timeout_s
        self.mode = "j"
        self.auto_mode = True
        self.q_hold = self.q.copy()
        self.mit = [dict(p=q, v=0.0, kp=0.0, kd=0.0, t=0.0) for q in self.q]
        self.last_mit_t = 0.0
        self.tau_meas = np.zeros(6)
        self.external = np.zeros(6)
        self.enabled = True
        self.disable_calls = 0
        self.ctrl_mode = 1
        self.teach_status = 0
        self.stamp = 0.0
        self._lock = threading.Lock()
        self._dt = 1.0 / rate_hz
        self._run = True
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()
        self.OPTIONS = NS(EFFECTOR=NS(AGX_GRIPPER="agx_gripper"))

    def gravity(self, q):
        return self.true_scale * arm_gravity(q) + payload_regressor(q) @ self.true_payload

    def _loop(self):
        while self._run:
            with self._lock:
                self._step(self._dt)
            time.sleep(self._dt)

    def _step(self, dt):
        g = self.gravity(self.q)
        if self.mode == "j":
            self.q = self.q + np.clip(self.q_hold - self.q, -1.0 * dt, 1.0 * dt)
            self.dq[:] = 0.0
            self.tau_meas = g + 0.02 * np.sign(self.q_hold - self.q + 1e-12)
        else:
            alive = self.mit_timeout_s is None or time.monotonic() - self.last_mit_t < self.mit_timeout_s
            tau = np.zeros(6)
            if alive:
                for i, c in enumerate(self.mit):
                    tau[i] = c["kp"] * (c["p"] - self.q[i]) + c["kd"] * (c["v"] - self.dq[i]) + c["t"]
            net = tau - g + self.external - self.friction * np.sign(self.dq) - 0.2 * self.dq
            self.dq = self.dq + net / INERTIA * dt
            self.q = self.q + self.dq * dt
            self.tau_meas = tau
        self.stamp += dt

    # ---------------------------------------------------- pyAgxArm subset

    def connect(self):
        pass

    def disconnect(self):
        self._run = False

    def get_firmware(self, timeout=1.0):
        return {"software_version": "S-V1.8-8", "hardware_version": "H-V1.2-1"}

    def init_effector(self, kind):
        return FakeGripper()

    def enable(self, joint_index=255):
        return self.enabled

    def disable(self, joint_index=255):
        self.disable_calls += 1
        raise AssertionError("disable() must never be called on PiperX")

    def electronic_emergency_stop(self):
        raise AssertionError("emergency stop must never be called on PiperX")

    def get_joint_angles(self):
        with self._lock:
            return NS(msg=self.q.tolist(), timestamp=self.stamp)

    def get_motor_states(self, i):
        with self._lock:
            return NS(msg=NS(velocity=self.dq[i - 1], torque=self.fb_sign[i - 1] * self.tau_meas[i - 1],
                             current=0.0, position=self.q[i - 1]), timestamp=self.stamp)

    def get_driver_states(self, i):
        return NS(msg=NS(motor_temp=35.0 + i, foc_temp=40.0,
                         foc_status=NS(driver_enable_status=self.enabled, collision_status=False,
                                       stall_status=False, driver_overcurrent=False,
                                       driver_error_status=False, driver_overheating=False,
                                       motor_overheating=False, voltage_too_low=False)))

    def get_arm_status(self):
        with self._lock:
            moving = self.mode == "j" and np.abs(self.q_hold - self.q).max() > 1e-4
            return NS(msg=NS(ctrl_mode=self.ctrl_mode,
                             mode_feedback=1 if self.mode == "j" else 4,
                             arm_status=0, teach_status=self.teach_status,
                             motion_status=int(moving)))

    def set_auto_set_motion_mode_enabled(self, enabled):
        self.auto_mode = enabled

    def set_speed_percent(self, percent=100):
        pass

    def set_motion_mode(self, mode):
        with self._lock:
            if mode == "mit":
                for i in range(6):
                    self.mit[i] = dict(p=self.q[i], v=0.0, kp=0.0, kd=0.0, t=0.0)
            if mode == "j":
                self.q_hold = self.q.copy()
            self.mode = mode
            self.dq[:] = 0.0

    def move_j(self, joints):
        if self.auto_mode:
            self.set_motion_mode("j")
        with self._lock:
            self.q_hold = np.array(joints, float)

    def move_mit(self, joint_index, p_des=0.0, v_des=0.0, kp=10.0, kd=0.8, t_ff=0.0):
        with self._lock:
            self.mit[joint_index - 1] = dict(p=p_des, v=v_des, kp=kp, kd=kd, t=t_ff)
            self.last_mit_t = time.monotonic()


class FakeGripper:
    def __init__(self):
        self.width = 0.05

    def get_gripper_status(self):
        return NS(msg=NS(value=self.width, force=0.0))

    def move_gripper_m(self, value=0.0, force=1.0):
        self.width = float(value)
