"""T9: drive the PiperX servers through ENPIRE's own YamRealEnv in one control mode.

Needs both servers (ports 11333/11334); a side not under test can be a
`server --side left --fake`. ENPIRE must be importable (default: the
third_party/ENPIRE checkout next to this repo) with gymnasium + opencv.

    python -m piperx_mit.enpire_check --mode joint     --move right
    python -m piperx_mit.enpire_check --mode cartesian --move right --amp 0.02
    python -m piperx_mit.enpire_check --mode delta_ee  --move both

Offline rehearsal (no hardware, ports 21333/21334, never the real ones):
    python -m piperx_mit.server --side left  --fake --port 21333
    python -m piperx_mit.server --side right --fake --port 21334 --tool gripper_right
    python -m piperx_mit.enpire_check --offline --yes --mode cartesian --move both

Sequence, each step waits for Enter (Ctrl-C at any prompt or during motion
stops sending; the servers keep holding the last target):
  1. YamRealEnv() connects and sends kp=kd=0 -> servers float (gravity comp).
  2. reset(alias="hover"): IK on HOVER_EE_POSE (ENPIRE_ROBOT_POSES_JSON), slow
     interpolation to it.
  3. Mode-specific motion on the --move side(s); the other side holds hover.
Errors are reported for <side>_grasp_site (the TCP) in the station world frame.
"""

import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
DEFAULT_ENPIRE = REPO.parent / "third_party" / "ENPIRE"
MODES = {"joint": "joint_position", "cartesian": "cartesian_position", "delta_ee": "delta_ee_pose"}
AXES = {"x": 0, "y": 1, "z": 2}
OFFLINE_PORTS = (21333, 21334)


def setup_env_vars(model):
    model = Path(model).resolve()
    os.environ.setdefault("CAP_TOP_CAMERA_BACKEND", "realsense")
    os.environ.setdefault("YAM_STATION_CALIBRATED_XML_PATH", str(model))
    os.environ.setdefault("ENPIRE_ROBOT_POSES_JSON", str(model.with_name("piperx_poses.json")))
    for key in ("CAP_TOP_CAMERA_BACKEND", "YAM_STATION_CALIBRATED_XML_PATH", "ENPIRE_ROBOT_POSES_JSON"):
        print(f"  {key}={os.environ[key]}")


def ask(msg, yes):
    if yes:
        print(msg)
    else:
        input(msg + " Enter to go, Ctrl-C to stop... ")


def side_state(env):
    return {s: env.get_observations(s) for s in ("left", "right")}


def joint_action(state, joints):
    a = {}
    for s in ("left", "right"):
        a[f"{s}_joint_pos"] = np.asarray(joints[s], np.float32)
        a[f"{s}_gripper_pos"] = state[s]["gripper_pos"]
    return a


def run_joint(env, move, joint, amp, duration):
    st = side_state(env)
    hold = {s: st[s]["joint_pos"].copy() for s in st}
    err = {s: 0.0 for s in move}
    t0 = time.monotonic()
    while (t := time.monotonic() - t0) < duration:
        target = {s: hold[s].copy() for s in hold}
        for s in move:
            target[s][joint] += np.radians(amp) * np.sin(2 * np.pi * t / 4.0)
        env.step(joint_action(st, target))
        now = side_state(env)
        for s in move:
            err[s] = max(err[s], abs(now[s]["joint_pos"][joint] - target[s][joint]))
    for s in move:
        print(f"[{s}] joint_position J{joint + 1} +-{amp} deg: max |q - q_cmd| = {np.degrees(err[s]):.2f} deg")


def ee_action(state, poses):
    from enpire.env.forge.robot.yam.kinematics import _quat_xyzw_to_rot6d

    a = {}
    for s in ("left", "right"):
        pos, quat = poses[s]
        a[f"{s}_ee_pos"] = np.asarray(pos, np.float32)
        a[f"{s}_ee_rot6d"] = _quat_xyzw_to_rot6d(quat)
        a[f"{s}_gripper_pos"] = state[s]["gripper_pos"]
    return a


def run_cartesian(env, move, amp, duration, yes):
    from scipy.spatial.transform import Rotation

    from enpire.env.forge.robot.constants import HOVER_EE_POSE

    st = side_state(env)
    # Hold the commanded hover target, not the measured pose: re-commanding a
    # sagged measurement lowers the target by the sag every time.
    hold = {s: (np.asarray(HOVER_EE_POSE[s]["position"], float),
                Rotation.from_euler("xyz", HOVER_EE_POSE[s]["rpy_deg"], degrees=True).as_quat())
            for s in st}
    for axis, k in AXES.items():
        ask(f"cartesian: {'+'.join(move)} grasp_site (tcp) world {axis} +-{amp * 100:.1f} cm, {duration:.0f} s.", yes)
        start = side_state(env)
        err = {s: 0.0 for s in move}
        t0 = time.monotonic()
        while (t := time.monotonic() - t0) < duration:
            poses = dict(hold)
            for s in move:
                p = hold[s][0].copy()
                p[k] += amp * np.sin(2 * np.pi * t / 4.0)
                poses[s] = (p, hold[s][1])
            env.step(ee_action(st, poses))
            now = side_state(env)
            for s in move:
                moved = now[s]["ee_pos"] - start[s]["ee_pos"]
                err[s] = max(err[s], float(np.linalg.norm(moved - (poses[s][0] - hold[s][0]))))
        for s in move:
            static = np.linalg.norm(start[s]["ee_pos"] - hold[s][0]) * 1000
            print(f"[{s}] cartesian {axis}: max tracking error {err[s] * 1000:.1f} mm "
                  f"(static tcp offset at start {static:.1f} mm, world)")


def _ee_mm(env, st, side):
    cmd = np.asarray(env.last_commanded_ee_pose[side]["pos"], float) * 1000
    meas = np.asarray(st[side]["ee_pos"], float) * 1000
    return cmd, meas


def seed_delta_ee_from_hover(env):
    """Seed the delta-EE accumulator from the hover command, not measured FK.

    ``reset(alias=hover)`` holds HOVER_EE (model z ~199.6 mm). ENPIRE then seeds
    ``last_commanded`` from measured joints (FK z ~188 mm on this arm). The first
    delta-EE segment would immediately command that sagged pose, so ``dp_z`` is
    the extra drop, not the sine — cartesian already avoids this by holding
    HOVER_EE_POSE instead of the measurement.
    """
    from enpire.env.forge.robot.constants import HOVER_JOINT_POSE

    env._seed_delta_ee_command(HOVER_JOINT_POSE)


def disable_yam_right_fixture_z_reanchor(env):
    """YAM snaps right commanded Z to measured on the first down-to-up.

    That is for a right-arm fixture contact; PiperX has none. The snap copies
    gravity sag into the command, so the z segment ends ~11 mm low and the
    rotation segment stays there. Clearing last Δz before convert makes the
    condition ``last_delta_z < 0 and delta_z > 0`` never fire.
    """
    inner = env._convert_from_delta_ee_to_cartesian

    def wrapped(action):
        pos = (env._last_delta_ee_pos or {}).get("right")
        if pos is not None:
            pos = np.asarray(pos, np.float32).copy()
            pos[2] = 0.0
            env._last_delta_ee_pos["right"] = pos
        return inner(action)

    env._convert_from_delta_ee_to_cartesian = wrapped


def run_delta_ee(env, move, amp, duration, hz, yes):
    from scipy.spatial.transform import Rotation

    from enpire.env.forge.robot.yam.kinematics import _quat_xyzw_to_rot6d

    identity = np.array([1, 0, 0, 0, 1, 0], np.float32)
    disable_yam_right_fixture_z_reanchor(env)
    seed_delta_ee_from_hover(env)
    st0 = side_state(env)
    print("delta_ee: YAM right-arm fixture z re-anchor disabled (PiperX has no fixture)")
    for s in move:
        cmd, meas = _ee_mm(env, st0, s)
        print(f"[{s}] delta_ee seed from hover cmd, not measured: "
              f"commanded_mm={np.round(cmd, 1).tolist()} measured_mm={np.round(meas, 1).tolist()}")
    segments = [(f"translate world {a}", AXES[a], None) for a in AXES] + [("rotate about world z", None, "z")]
    for name, k, rot_axis in segments:
        ask(f"delta_ee: {'+'.join(move)} {name}, {duration:.0f} s (out and back).", yes)
        st = side_state(env)
        start = {s: st[s]["ee_pos"].astype(float).copy() for s in st}
        q_start = {s: Rotation.from_quat(st[s]["ee_quat"]) for s in st}
        q_start_deg = {s: np.degrees(st[s]["joint_pos"]).copy() for s in st}
        n = int(duration * hz)
        for i in range(n):
            # one sine period: sum of deltas returns to the start
            dphase = np.cos(2 * np.pi * i / n) * 2 * np.pi / n
            action = {}
            for s in ("left", "right"):
                d, r = np.zeros(3, np.float32), identity
                if s in move:
                    if k is not None:
                        d[k] = amp * dphase
                    else:
                        r = _quat_xyzw_to_rot6d(
                            Rotation.from_euler(rot_axis, np.radians(10.0) * dphase).as_quat())
                action[f"{s}_ee_pos"], action[f"{s}_ee_rot6d"] = d, r
                action[f"{s}_gripper_pos"] = st[s]["gripper_pos"]
            env.step(action)
        for _ in range(int(0.5 * hz)):
            env.step({**{f"{s}_ee_pos": np.zeros(3, np.float32) for s in ("left", "right")},
                      **{f"{s}_ee_rot6d": identity for s in ("left", "right")},
                      **{f"{s}_gripper_pos": st[s]["gripper_pos"] for s in ("left", "right")}})
        now = side_state(env)
        for s in move:
            dp = (now[s]["ee_pos"] - start[s]) * 1000
            dr = np.degrees((Rotation.from_quat(now[s]["ee_quat"]) * q_start[s].inv()).magnitude())
            cmd_end, meas_end = _ee_mm(env, now, s)
            print(f"[{s}] delta_ee {name}: back at start? dp_mm={np.round(dp, 1).tolist()} dR={dr:.2f} deg "
                  f"(peak was {amp * 100:.1f} cm{' / 10 deg' if rot_axis else ''})")
            print(f"[{s}]   start q_deg={np.round(q_start_deg[s], 1).tolist()} "
                  f"tcp_mm={np.round(start[s] * 1000, 1).tolist()}")
            print(f"[{s}]   end   q_deg={np.round(np.degrees(now[s]['joint_pos']), 1).tolist()} "
                  f"tcp_mm={np.round(meas_end, 1).tolist()} commanded_mm={np.round(cmd_end, 1).tolist()}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", choices=sorted(MODES), required=True)
    ap.add_argument("--move", choices=["left", "right", "both"], default="right")
    ap.add_argument("--joint", type=int, default=1, help="joint mode: 1..6")
    ap.add_argument("--amp", type=float, default=None,
                    help="joint: deg (default 5); cartesian/delta_ee: m (default 0.02)")
    ap.add_argument("--duration", type=float, default=8.0, help="seconds per segment")
    ap.add_argument("--hz", type=float, default=30.0)
    ap.add_argument("--model", default=str(REPO / "models" / "piperx_station.xml"))
    ap.add_argument("--enpire", default=str(DEFAULT_ENPIRE))
    ap.add_argument("--offline", action="store_true",
                    help=f"use ports {OFFLINE_PORTS} (servers started with --fake --port ...), never the real ones")
    ap.add_argument("--yes", action="store_true", help="no Enter prompts; only allowed with --offline")
    args = ap.parse_args(argv)
    if args.yes and not args.offline:
        raise SystemExit("--yes is only allowed with --offline")
    amp = args.amp if args.amp is not None else (5.0 if args.mode == "joint" else 0.02)
    move = ["left", "right"] if args.move == "both" else [args.move]

    setup_env_vars(args.model)
    sys.path.insert(0, args.enpire)
    from enpire.env.forge.robot.yam import yam_real_env
    from enpire.env.forge.robot.yam.yam_real_env import YamRealEnv

    if args.offline:
        yam_real_env.LEFT_FOLLOWER_PORT, yam_real_env.RIGHT_FOLLOWER_PORT = OFFLINE_PORTS
    print(f"  ports left={yam_real_env.LEFT_FOLLOWER_PORT} right={yam_real_env.RIGHT_FOLLOWER_PORT}"
          f"{' (offline)' if args.offline else ' (REAL servers)'}")

    ask("Connect: both servers switch to float (kp=kd=0) until hover reset.", args.yes)
    env = YamRealEnv(control_mode=MODES[args.mode], policy_control_freq=args.hz, enable_cameras=False,
                     enabled_camera_names=(), reset_max_joint_velocity=0.3)
    try:
        ask("Reset to hover (both arms, ~0.3 rad/s).", args.yes)
        env.reset(options={"alias": "hover"})
        st = side_state(env)
        from enpire.env.forge.robot.constants import HOVER_EE_POSE

        for s in ("left", "right"):
            hover = np.asarray(HOVER_EE_POSE[s]["position"], float) * 1000
            meas = np.round(st[s]["ee_pos"] * 1000, 1)
            print(f"[{s}] at hover: q_deg={np.round(np.degrees(st[s]['joint_pos']), 1).tolist()} "
                  f"tcp world xyz_mm={meas.tolist()} "
                  f"(commanded hover {np.round(hover, 1).tolist()}, "
                  f"static d={np.round(meas - hover, 1).tolist()} mm)")
        if args.mode == "joint":
            ask(f"joint_position: {'+'.join(move)} J{args.joint} +-{amp} deg, {args.duration:.0f} s.", args.yes)
            run_joint(env, move, args.joint - 1, amp, args.duration)
        elif args.mode == "cartesian":
            run_cartesian(env, move, amp, args.duration, args.yes)
        else:
            run_delta_ee(env, move, amp, args.duration, args.hz, args.yes)
        print("done; servers hold the last target (Ctrl-C each server to MOVE J hold)")
    except KeyboardInterrupt:
        print("\nstopped; servers hold the last target")
    finally:
        env.close()


if __name__ == "__main__":
    main()
