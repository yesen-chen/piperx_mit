"""YAM-compatible follower server for PiperX.

Speaks the portal RPC surface of ENPIRE's FollowerRobotServer and ASPIRE's
FollowerArmServer, so their FollowerRobotClient connects unchanged:

  get_joint_pos           -> 7 values: six joints (rad) + gripper (0 closed, 1 open)
  command_joint_pos(pos)  -> 7 (or 6) values, default gains
  command_joint_state(d)  -> d["pos"], optional d["kp"], d["kd"] in YAM units
  get_observations        -> joint_pos(6), gripper_pos(1), joint_vel/joint_eff/
                             gravity_comp/force_feedback_torque (7, gripper slot 0)
  get_motor_temperatures  -> 7 values, gripper NaN (alias get_motor_temps)
  get_health, stop        -> ASPIRE extras; stop holds the measured pose in MIT

Gains arrive in YAM units and are scaled per joint by PIPER_KP / YAM_KP, so a
client sending the YAM defaults gets the PiperX defaults and kp = kd = 0 gives
gravity-compensated float, as on YAM.

The 200 Hz MIT loop linearly interpolates each new target over the gap
since the previous command (default 1/30 s, matching ENPIRE), then holds.
That turns a 30 Hz staircase into a 200 Hz trajectory; a 200 Hz client is
unchanged because the measured gap is already one servo tick.

The servo keeps holding the last target when clients go quiet or disconnect.
If the servo trips, the arm is already in a MOVE J hold: commands then raise,
observations keep working, and the server has to be restarted.
"""

import argparse
import signal
import sys
import time

import numpy as np

from .arm import Q_MAX, Q_MIN, Limits, PiperXMIT, open_robot, read_state
from .gravity import Tool
from .side import add_side_args, check_tool_exists, resolve_side

YAM_KP = np.array([80.0, 80.0, 80.0, 40.0, 10.0, 10.0])
YAM_KD = np.array([5.0, 5.0, 5.0, 1.5, 1.5, 1.5])
PIPER_KP = np.array([20.0, 30.0, 25.0, 10.0, 6.0, 4.0])
PIPER_KD = np.array([1.0, 1.5, 1.2, 0.4, 0.3, 0.2])
LIMIT_TOL = 0.05                # rad beyond the joint limits before a target is rejected
GRIPPER_DEADBAND_M = 0.0005


class PiperXFollower:
    def __init__(self, robot, gripper, servo, *, kp=PIPER_KP, kd=PIPER_KD,
                 gripper_max_m=0.1, gripper_force=2.0):
        self.robot, self.gripper, self.servo = robot, gripper, servo
        self.kp, self.kd = np.asarray(kp, float), np.asarray(kd, float)
        self.kp_scale, self.kd_scale = self.kp / YAM_KP, self.kd / YAM_KD
        self.gripper_max_m = gripper_max_m
        self.gripper_force = gripper_force
        self._gripper_sent = None
        self._accepted_at = None

    # ------------------------------------------------------------- commands

    def command_joint_state(self, joint_state):
        if not self.servo.running:
            raise RuntimeError(f"servo stopped ({self.servo.trip_reason}); arm is in MOVE J hold, "
                               "restart the server")
        pos = np.asarray(joint_state["pos"], float).reshape(-1)
        if pos.size not in (6, 7):
            raise ValueError(f"pos must have 6 or 7 entries, got {pos.size}")
        if not np.isfinite(pos).all():
            raise ValueError("pos contains non-finite values")
        arm = pos[:6]
        bad = np.flatnonzero((arm < Q_MIN - LIMIT_TOL) | (arm > Q_MAX + LIMIT_TOL))
        if bad.size:
            raise ValueError("target outside PiperX limits: " + ", ".join(
                f"J{j + 1}={np.degrees(arm[j]):+.1f} deg" for j in bad))
        kp, kd = joint_state.get("kp"), joint_state.get("kd")
        kp = self.kp if kp is None else np.asarray(kp, float).reshape(-1)[:6] * self.kp_scale
        kd = self.kd if kd is None else np.asarray(kd, float).reshape(-1)[:6] * self.kd_scale
        self.servo.set_target(arm, kp, kd)
        if pos.size == 7:
            self._command_gripper(pos[6])
        self._accepted_at = time.monotonic()
        return {"accepted": True, "accepted_at": self._accepted_at}

    def command_joint_pos(self, joint_pos):
        return self.command_joint_state({"pos": joint_pos})

    def stop(self):
        st = self._state()
        if self.servo.running:
            self.servo.set_target(st.q)
        return {"stopped": True}

    def _command_gripper(self, normalized):
        width = float(np.clip(normalized, 0.0, 1.0)) * self.gripper_max_m
        if self.gripper is None:
            return
        if self._gripper_sent is not None and abs(width - self._gripper_sent) < GRIPPER_DEADBAND_M:
            return
        self.gripper.move_gripper_m(value=width, force=self.gripper_force)
        self._gripper_sent = width

    # ---------------------------------------------------------- observations

    def _state(self):
        st = self.servo.last_state if self.servo.running else None
        st = st or read_state(self.robot, self.gripper)
        if st is None:
            raise RuntimeError("no joint feedback")
        return st

    def _gripper_normalized(self, st):
        if not np.isfinite(st.gripper_m):
            return 0.0
        return float(np.clip(st.gripper_m / self.gripper_max_m, 0.0, 1.0))

    def get_joint_pos(self):
        st = self._state()
        return np.r_[st.q, self._gripper_normalized(st)]

    def get_observations(self):
        st = self._state()
        opening = min(max(st.gripper_m, 0.0), 0.1) if np.isfinite(st.gripper_m) else 0.0
        grav = self.servo.tool.gravity(st.q, opening)
        eff = np.asarray(self.servo.tool.feedback_sign, float) * st.tau
        return {
            "joint_pos": st.q.copy(),
            "gripper_pos": np.array([self._gripper_normalized(st)]),
            "joint_vel": np.r_[st.dq, 0.0],
            "joint_eff": np.r_[eff, 0.0],
            "gravity_comp": np.r_[grav, 0.0],
            "force_feedback_torque": np.r_[eff - grav, 0.0],
        }

    def get_motor_temperatures(self):
        temps = np.full(7, np.nan, dtype=np.float32)
        for i in range(6):
            ds = self.robot.get_driver_states(i + 1)
            if ds is not None:
                temps[i] = float(ds.msg.motor_temp)
        return temps

    def get_health(self):
        return {
            "running": self.servo.running,
            "trip_reason": self.servo.trip_reason,
            "has_target": self._accepted_at is not None,
            "buffered_target_age_s": None if self._accepted_at is None
            else time.monotonic() - self._accepted_at,
            "tool": self.servo.tool.name,
            "kp": self.servo.kp.tolist(),
            "kd": self.servo.kd.tolist(),
        }

    # ----------------------------------------------------------------- serve

    def make_server(self, port):
        import portal

        server = portal.Server(port, errors=False)
        for name, fn in (("get_joint_pos", self.get_joint_pos),
                         ("command_joint_pos", self.command_joint_pos),
                         ("command_joint_state", self.command_joint_state),
                         ("get_observations", self.get_observations),
                         ("get_motor_temperatures", self.get_motor_temperatures),
                         ("get_motor_temps", self.get_motor_temperatures),
                         ("get_health", self.get_health),
                         ("stop", self.stop)):
            server.bind(name, fn)
        return server


def _vec(text):
    v = [float(x) for x in text.split(",")]
    return v * 6 if len(v) == 1 else v


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_side_args(ap, port=True)
    ap.add_argument("--kp", type=_vec, default=PIPER_KP.tolist(), help="PiperX gains matching YAM defaults")
    ap.add_argument("--kd", type=_vec, default=PIPER_KD.tolist())
    ap.add_argument("--gripper-max-m", type=float, default=None,
                    help="width at normalized 1.0 (default: tool tcp.gripper_max_m)")
    ap.add_argument("--gripper-force", type=float, default=2.0, help="N, passed to move_gripper_m")
    ap.add_argument("--fake", action="store_true", help="serve the offline simulator")
    args = resolve_side(ap.parse_args(argv))
    check_tool_exists(args)

    if args.fake:
        from .sim import FakeRobot
        robot = FakeRobot()
        gripper = robot.init_effector(None)
    else:
        robot, gripper = open_robot(args.channel)
    tool = Tool.load(args.tool)
    gripper_max_m = args.gripper_max_m if args.gripper_max_m is not None else tool.tcp.gripper_max_m
    servo = PiperXMIT(robot, gripper, tool=tool, kp=args.kp, kd=args.kd, limits=Limits())
    follower = PiperXFollower(robot, gripper, servo, kp=args.kp, kd=args.kd,
                              gripper_max_m=gripper_max_m, gripper_force=args.gripper_force)
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))

    servo.start()
    server = follower.make_server(args.port)
    server.start(block=False)
    print(f"PiperX follower on :{args.port}  side={args.side}  channel={args.channel}  "
          f"tool={tool.name}  gripper_max_m={gripper_max_m}  kp={args.kp}  kd={args.kd}", flush=True)
    print("holding entry pose; Ctrl-C = MOVE J hold and exit", flush=True)
    reported = False
    try:
        while True:
            if not server.loop.running or not server.socket.thread.running:
                raise RuntimeError(f"portal server died: {server.socket.error!r}")
            if not servo.running and not reported:
                print(f"SERVO STOPPED: {servo.trip_reason}. Arm is in MOVE J hold; commands are "
                      "rejected until restart.", flush=True)
                reported = True
            time.sleep(0.2)
    except KeyboardInterrupt:
        pass
    finally:
        servo.stop("server exit")
        if server.running:
            server.close(timeout=1.0)
        print(f"MOVE J hold at measured pose ({servo.trip_reason})", flush=True)
        time.sleep(0.2)
        robot.disconnect()


if __name__ == "__main__":
    main()
