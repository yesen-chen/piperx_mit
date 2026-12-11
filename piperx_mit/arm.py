"""PiperX (S-V1.8-8) joint impedance servo over MIT mode.

Per tick, for each joint:  tau = kp*(p_des - q) + kd*(0 - dq) + g(q)
Sparse clients (ENPIRE at 30 Hz) are linearly interpolated to the 200 Hz
MIT loop over the measured inter-command gap, then held.
`pyAgxArm`'s PIPER_X/V188 driver applies the J4/J5 sign flip and torque
coefficient c inside move_mit, so everything here is in URDF joint coordinates.

Never calls disable() or electronic_emergency_stop(): on this arm both let it
drop. Every stop path hands over to a MOVE J hold at the measured pose.
"""

import threading
import time
from collections import deque
from dataclasses import dataclass, field

import numpy as np

from .gravity import Tool

Q_MIN = np.radians([-150.0, 0.0, -170.0, -89.0, -89.0, -180.0])
Q_MAX = np.radians([150.0, 180.0, 0.0, 89.0, 89.0, 180.0])
LIMIT_MARGIN = np.radians(2.0)
TORQUE_C = np.array([1.0, 1.0, 1.0, 1.0723, 1.016565, 0.813252])
TFF_MAX = 16.0 * TORQUE_C
FIRMWARE = "S-V1.8-8"
INTERP_DEFAULT_S = 1.0 / 30.0   # first command, or unknown client rate
INTERP_MAX_S = 0.1              # do not stretch a late packet across a long gap
FLOAT_KP = 1e-6                 # kp at or below this is float: the target follows the arm
GAIN_RAMP_S = 0.3               # kp/kd ramp when a joint leaves float


@dataclass
class State:
    t: float
    q: np.ndarray
    dq: np.ndarray
    tau: np.ndarray
    enabled: np.ndarray
    driver_fault: list
    ctrl_mode: int
    mode_feed: int
    arm_status: int
    teach_status: int
    gripper_m: float
    q_stamp: float


@dataclass
class Limits:
    max_joint_vel: float = 1.5      # rad/s, target slew per joint
    tau_pd_max: np.ndarray = field(default_factory=lambda: np.array([6.0, 8.0, 6.0, 3.0, 3.0, 2.0]))
    dq_trip: float = 3.0            # rad/s, any joint
    stale_s: float = 0.05           # no new joint feedback


class SafetyTrip(RuntimeError):
    pass


_FAULT_BITS = ("collision_status", "stall_status", "driver_overcurrent", "driver_error_status",
               "driver_overheating", "motor_overheating", "voltage_too_low")


def read_state(robot, gripper=None):
    ja = robot.get_joint_angles()
    if ja is None:
        return None
    dq, tau, enabled, faults = np.zeros(6), np.zeros(6), np.zeros(6, bool), []
    for i in range(6):
        ms = robot.get_motor_states(i + 1)
        if ms is not None:
            dq[i], tau[i] = ms.msg.velocity, ms.msg.torque
        ds = robot.get_driver_states(i + 1)
        if ds is not None:
            st = ds.msg.foc_status
            enabled[i] = st.driver_enable_status
            bad = [k for k in _FAULT_BITS if getattr(st, k, False)]
            if bad:
                faults.append((i + 1, bad))
    st = robot.get_arm_status()
    if st is None:
        ctrl, mode, status, teach = -1, -1, -1, -1
    else:
        ctrl, mode, status = int(st.msg.ctrl_mode), int(st.msg.mode_feedback), int(st.msg.arm_status)
        teach = int(getattr(st.msg, "teach_status", 0))
    width = float("nan")
    if gripper is not None:
        gs = gripper.get_gripper_status()
        if gs is not None:
            width = float(gs.msg.value)
    return State(time.monotonic(), np.array(ja.msg, float), dq, tau, enabled, faults,
                 ctrl, mode, status, teach, width, float(ja.timestamp))


def connect_passive(channel="can0", check_firmware=True):
    """Connect and listen only: no enable, no mode change, no motion command."""
    from pyAgxArm import AgxArmFactory, ArmModel, PiperFW, create_agx_arm_config

    cfg = create_agx_arm_config(robot=ArmModel.PIPER_X, firmeware_version=PiperFW.V188,
                                interface="socketcan", channel=channel, bitrate=1000000)
    robot = AgxArmFactory.create_arm(cfg)
    robot.connect()
    time.sleep(0.3)
    if check_firmware:
        fw = robot.get_firmware(timeout=2.0)
        sw = (fw or {}).get("software_version", "")
        if FIRMWARE not in sw:
            robot.disconnect()
            raise RuntimeError(f"expected firmware {FIRMWARE}, got {fw!r}")
    return robot


def open_robot(channel="can0", check_firmware=True):
    robot = connect_passive(channel, check_firmware)
    gripper = robot.init_effector(robot.OPTIONS.EFFECTOR.AGX_GRIPPER)
    deadline = time.monotonic() + 5.0
    while not robot.enable():
        if time.monotonic() > deadline:
            robot.disconnect()
            raise RuntimeError("arm did not report all six joints enabled within 5 s")
        time.sleep(0.02)
    return robot, gripper


def hold_movej(robot, q, speed_percent=None):
    """Firmware position hold at q (MOVE J). Used for every exit path."""
    robot.set_auto_set_motion_mode_enabled(True)
    if speed_percent is not None:
        robot.set_speed_percent(int(speed_percent))
    robot.move_j([float(x) for x in q])


def wait_motion_done(robot, timeout=10.0, settle_s=0.3):
    """Wait until the arm reports target reached for settle_s."""
    t_end = time.monotonic() + timeout
    t_ok = None
    time.sleep(0.15)
    while time.monotonic() < t_end:
        st = robot.get_arm_status()
        if st is not None and int(st.msg.motion_status) == 0:
            t_ok = t_ok or time.monotonic()
            if time.monotonic() - t_ok >= settle_s:
                return True
        else:
            t_ok = None
        time.sleep(0.01)
    return False


class PiperXMIT:
    """200 Hz MIT servo thread holding/tracking a joint target with gravity feedforward."""

    def __init__(self, robot, gripper=None, *, tool=None, kp, kd, rate_hz=200.0,
                 ramp_s=0.5, limits=None, log_seconds=300.0):
        self.robot, self.gripper = robot, gripper
        self.tool = tool or Tool()
        self.kp = np.asarray(kp, float).copy()
        self.kd = np.asarray(kd, float).copy()
        self.dt = 1.0 / rate_hz
        self.ramp_s = ramp_s
        self.lim = limits or Limits()
        self.q_lo, self.q_hi = Q_MIN + LIMIT_MARGIN, Q_MAX - LIMIT_MARGIN

        self._lock = threading.Lock()
        self._goal = None
        self._q_cmd = None
        self._interp_from = None
        self._interp_t0 = 0.0
        self._interp_dt = self.dt
        self._last_target_t = None
        self._gain_t0 = np.full(6, -np.inf)
        self._pause_until = 0.0
        self._t_enter = 0.0
        self._thread = None
        self._running = False
        self.trip_reason = None
        self.exit_q = None
        self.last_state = None
        self.last_tau_g = np.zeros(6)
        self.dq_fd = np.zeros(6)
        self.saturation_count = np.zeros(6, int)
        self.log = deque(maxlen=int(log_seconds * rate_hz))

    # ---------------------------------------------------------------- public

    def start(self):
        st = read_state(self.robot, self.gripper)
        if st is None:
            raise RuntimeError("no joint feedback")
        # V1.8.8 keeps ctrl_mode=2 (teaching owner) after the teach light goes
        # off. That is the usual start state after dragging to a pose. PiperPilot
        # and a prior live trial on this arm enter MIT from here; requiring
        # CAN owner (ctrl_mode=1) was a false reject. Only block active drag
        # or trajectory replay (teach_status 1 / 3-5 / 7).
        if st.teach_status in (1, 3, 4, 5, 7):
            raise RuntimeError(
                f"arm is actively teaching (teach_status={st.teach_status}, "
                f"ctrl_mode={st.ctrl_mode}); turn the teach light off first")
        if not st.enabled.all():
            raise RuntimeError(f"not all joints enabled: {st.enabled.tolist()}")
        if st.driver_fault:
            raise RuntimeError(f"driver fault before start: {st.driver_fault}")
        q0 = np.clip(st.q, self.q_lo, self.q_hi)
        with self._lock:
            self._goal = q0.copy()
            self._q_cmd = q0.copy()
            self._interp_from = q0.copy()
            self._interp_t0 = time.monotonic()
            self._interp_dt = self.dt
            self._last_target_t = None
        self.last_state = st
        self.robot.set_auto_set_motion_mode_enabled(False)
        self.robot.set_motion_mode("mit")
        self._t_enter = time.monotonic()
        self._running = True
        self._thread = threading.Thread(target=self._run, name="piperx-mit", daemon=True)
        self._thread.start()

    def set_target(self, q, kp=None, kd=None):
        q = np.clip(np.asarray(q, float), self.q_lo, self.q_hi)
        now = time.monotonic()
        with self._lock:
            floating = self.kp <= FLOAT_KP
            if self._q_cmd is not None:
                if self.last_state is not None:
                    # A floating joint's command is wherever the arm is, so a
                    # stiff target taken over from float starts from there.
                    self._q_cmd[floating] = self.last_state.q[floating]
                gap = None if self._last_target_t is None else now - self._last_target_t
                self._interp_dt = (INTERP_DEFAULT_S if gap is None
                                   else float(np.clip(gap, self.dt, INTERP_MAX_S)))
                self._interp_from = self._q_cmd.copy()
                self._interp_t0 = now
                self._last_target_t = now
            self._goal = q
            self._set_gains_locked(kp, kd, now)

    def set_gains(self, kp=None, kd=None):
        with self._lock:
            self._set_gains_locked(kp, kd, time.monotonic())

    def _set_gains_locked(self, kp, kd, now):
        if kp is not None:
            kp = np.asarray(kp, float).copy()
            self._gain_t0[(self.kp <= FLOAT_KP) & (kp > FLOAT_KP)] = now
            self.kp = kp
        if kd is not None:
            self.kd = np.asarray(kd, float).copy()

    @property
    def goal(self):
        with self._lock:
            return None if self._goal is None else self._goal.copy()

    def pause_tx(self, seconds):
        """Stop sending MIT frames for `seconds` (dropout characterization)."""
        self._pause_until = time.monotonic() + seconds

    @property
    def running(self):
        return self._running

    def stop(self, reason="stop"):
        """Leave MIT and hold the measured pose in MOVE J. Safe to call repeatedly."""
        if self._thread is not None and threading.current_thread() is not self._thread:
            if self._running and self.trip_reason is None:
                self.trip_reason = reason
            self._running = False
            self._thread.join(timeout=1.0)
        self._running = False
        if self.exit_q is None:
            st = read_state(self.robot, self.gripper)
            q = st.q if st is not None else (self.last_state.q if self.last_state else None)
            if q is not None:
                hold_movej(self.robot, q)
                self.exit_q = q
            if self.trip_reason is None:
                self.trip_reason = reason

    def save_log(self, path):
        rows = list(self.log)
        if not rows:
            return None
        np.savez_compressed(path, **{k: np.array([r[k] for r in rows]) for k in rows[0]},
                            tool=self.tool.name, trip_reason=str(self.trip_reason))
        return path

    # --------------------------------------------------------------- servo

    def _run(self):
        next_t = time.monotonic()
        last_stamp, last_new = None, time.monotonic()
        q_prev, t_prev = None, None
        self.dq_fd = np.zeros(6)
        try:
            while self._running:
                next_t += self.dt
                now = time.monotonic()
                st = read_state(self.robot, self.gripper)
                if st is None:
                    raise SafetyTrip("joint feedback lost")
                if st.q_stamp != last_stamp:
                    last_stamp, last_new = st.q_stamp, now
                    if q_prev is not None and st.q_stamp > t_prev:
                        raw = (st.q - q_prev) / (st.q_stamp - t_prev)
                        self.dq_fd += 0.3 * (raw - self.dq_fd)
                    q_prev, t_prev = st.q, st.q_stamp
                elif now - last_new > self.lim.stale_s:
                    raise SafetyTrip(f"no new joint feedback for {now - last_new:.3f} s")
                if st.driver_fault:
                    raise SafetyTrip(f"driver fault {st.driver_fault}")
                if not st.enabled.all():
                    raise SafetyTrip(f"joint disabled: J{(np.flatnonzero(~st.enabled) + 1).tolist()}")
                if np.abs(self.dq_fd).max() > self.lim.dq_trip:
                    j = int(np.abs(self.dq_fd).argmax())
                    raise SafetyTrip(f"J{j + 1} speed {self.dq_fd[j]:+.2f} rad/s > {self.lim.dq_trip}")
                self.last_state = st
                self._tick(st, now)
                sleep = next_t - time.monotonic()
                if sleep > 0:
                    time.sleep(sleep)
                else:
                    next_t = time.monotonic()
        except SafetyTrip as e:
            self.trip_reason = str(e)
        except Exception as e:  # noqa: BLE001 - any servo error must end in a hold
            self.trip_reason = f"servo error: {e!r}"
        finally:
            self._running = False
            if self.exit_q is None and self.last_state is not None:
                try:
                    hold_movej(self.robot, self.last_state.q)
                    self.exit_q = self.last_state.q
                except Exception as e:  # noqa: BLE001
                    self.trip_reason = f"{self.trip_reason}; MOVE J hold failed: {e!r}"

    def _tick(self, st, now):
        with self._lock:
            kp_full, kd_full = self.kp.copy(), self.kd.copy()
            floating = kp_full <= FLOAT_KP
            # Float ignores the client position: the command tracks the arm.
            self._goal[floating] = st.q[floating]
            self._interp_from[floating] = st.q[floating]
            self._q_cmd[floating] = st.q[floating]
            goal, q_from, t0, T = self._goal, self._interp_from, self._interp_t0, self._interp_dt
            step = self.lim.max_joint_vel * self.dt
            s = 1.0 if T <= 0 else min(1.0, max(0.0, (now - t0) / T))
            desired = q_from + s * (goal - q_from)
            self._q_cmd = self._q_cmd + np.clip(desired - self._q_cmd, -step, step)
            q_cmd = self._q_cmd.copy()
            leave_float = np.clip((now - self._gain_t0) / GAIN_RAMP_S, 0.0, 1.0)

        ramp = min(1.0, max(0.02, (now - self._t_enter) / self.ramp_s)) if self.ramp_s > 0 else 1.0
        ramp = np.minimum(ramp, leave_float)
        kp, kd = kp_full * ramp, kd_full * ramp

        opening = st.gripper_m if np.isfinite(st.gripper_m) else 0.0
        tau_g = np.clip(self.tool.gravity(st.q, min(max(opening, 0.0), 0.1)), -TFF_MAX, TFF_MAX)
        self.last_tau_g = tau_g

        # Saturating the spring bounds the corrective torque when blocked or pushed far.
        err = q_cmd - st.q
        max_err = np.where(kp > 1e-6, self.lim.tau_pd_max / np.maximum(kp, 1e-6), np.inf)
        sat = np.abs(err) > max_err
        self.saturation_count += sat
        p_des = st.q + np.clip(err, -max_err, max_err)

        sent = now >= self._pause_until
        if sent:
            for i in range(6):
                # v_des stays 0: a per-tick velocity from jittery client packets
                # makes kd inject a square-wave torque (audible buzz on hardware).
                self.robot.move_mit(i + 1, p_des=float(p_des[i]), v_des=0.0,
                                    kp=float(kp[i]), kd=float(kd[i]), t_ff=float(tau_g[i]))
        self.log.append(dict(t=now, q=st.q, dq=st.dq, dq_fd=self.dq_fd.copy(), tau=st.tau,
                             q_cmd=q_cmd,
                             p_des=p_des, kp=kp, kd=kd, tau_g=tau_g, sent=sent,
                             mode=st.mode_feed, gripper=st.gripper_m))
