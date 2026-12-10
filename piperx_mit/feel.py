"""Hands-on MIT tests on the real arm.

  float    near-zero spring, gravity feedforward only: the arm should hover and
           move freely by hand. Steady drift means the gravity model is off.
  spring   joint springs around the entry pose: push, release, watch it return.
  dropout  spring hold, then stop sending MIT frames for 0.1 / 0.5 / 2 s to see
           what V1.8.8 does when the host goes quiet.

Ctrl-C at any time leaves MIT into a MOVE J hold at the measured pose.
"""

import argparse
import time
from pathlib import Path

import numpy as np

from .arm import Limits, PiperXMIT, open_robot
from .gravity import Tool
from .side import add_side_args, check_tool_exists, resolve_side

FLOAT_KP = [0.5] * 6
FLOAT_KD = [1.0, 1.5, 1.2, 0.5, 0.5, 0.3]
SPRING_KP = [10, 20, 15, 6, 4, 3]
SPRING_KD = [0.5, 1.0, 0.8, 0.3, 0.3, 0.2]
LOG_DIR = Path.home() / "piperx_logs" / "mit"


def _vec(text):
    v = [float(x) for x in text.split(",")]
    return v * 6 if len(v) == 1 else v


def _deg(v):
    return " ".join(f"{x:+7.2f}" for x in np.degrees(v))


def _nm(v):
    return " ".join(f"{x:+6.2f}" for x in v)


def _print_status(servo, q0):
    st = servo.last_state
    if st is None:
        return
    print(f"dq_from_entry deg [{_deg(st.q - q0)}]  tau_g [{_nm(servo.last_tau_g)}]  "
          f"tau_meas [{_nm(st.tau)}]  mode={st.mode_feed}", flush=True)


def _summary(servo, q0):
    rows = list(servo.log)
    if not rows:
        return
    q = np.array([r["q"] for r in rows])
    last = q[-min(len(q), 200):]
    print("\n--- summary ---")
    print(f"samples {len(rows)}  trip/exit: {servo.trip_reason}")
    print(f"final offset from entry (deg) [{_deg(last.mean(0) - q0)}]")
    print(f"max |offset| (deg)            [{_deg(np.abs(q - q0).max(0))}]")
    print(f"spring saturation ticks       {servo.saturation_count.tolist()}")


def _dropout(servo, pauses):
    for pause in pauses:
        input(f"\n[dropout] Enter to stop MIT frames for {pause:.1f} s (Ctrl-C to abort)... ")
        if not servo.running:
            return
        i0 = len(servo.log)
        q_start = servo.last_state.q.copy()
        servo.pause_tx(pause)
        time.sleep(pause + 1.5)
        rows = list(servo.log)[i0:]
        q = np.array([r["q"] for r in rows])
        sent = np.array([r["sent"] for r in rows])
        gap = q[~sent] if (~sent).any() else q[:1]
        print(f"[dropout {pause:.1f}s] max move during gap (deg) [{_deg(np.abs(gap - q_start).max(0))}]")
        print(f"[dropout {pause:.1f}s] max move incl. 1.5 s after   [{_deg(np.abs(q - q_start).max(0))}]")
        if not servo.running:
            print(f"servo stopped: {servo.trip_reason}")
            return


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["float", "spring", "dropout"])
    add_side_args(ap)
    ap.add_argument("--kp", type=_vec, help="one value or six, comma separated")
    ap.add_argument("--kd", type=_vec)
    ap.add_argument("--duration", type=float, default=60.0)
    ap.add_argument("--ramp", type=float, default=0.5)
    ap.add_argument("--pauses", type=_vec, default=[0.1, 0.5, 2.0])
    ap.add_argument("--fake", action="store_true", help="run against the offline simulator")
    args = resolve_side(ap.parse_args(argv))
    check_tool_exists(args)

    if args.mode == "float":
        kp, kd = args.kp or FLOAT_KP, args.kd or FLOAT_KD
    else:
        kp, kd = args.kp or SPRING_KP, args.kd or SPRING_KD
    tool = Tool.load(args.tool)

    if args.fake:
        from .sim import FakeRobot
        robot = FakeRobot()
        gripper = robot.init_effector(None)
    else:
        robot, gripper = open_robot(args.channel)
    servo = PiperXMIT(robot, gripper, tool=tool, kp=kp, kd=kd, ramp_s=args.ramp, limits=Limits())

    print(f"mode={args.mode} side={args.side} channel={args.channel} tool={tool.name} "
          f"kp={list(kp)} kd={list(kd)}")
    servo.start()
    q0 = servo.goal
    st0 = servo.last_state
    print(f"MIT active, holding entry pose (deg) [{_deg(q0)}]. "
          f"ctrl_mode={st0.ctrl_mode} teach_status={st0.teach_status} "
          f"mode_feed={st0.mode_feed}. Ctrl-C = MOVE J hold.")
    t_end = time.monotonic() + args.duration
    try:
        if args.mode == "dropout":
            time.sleep(1.5)
            _dropout(servo, args.pauses)
        else:
            while servo.running and time.monotonic() < t_end:
                time.sleep(0.5)
                _print_status(servo, q0)
    except KeyboardInterrupt:
        pass
    finally:
        servo.stop("operator stop")
        LOG_DIR.mkdir(parents=True, exist_ok=True)
        prefix = f"{args.mode}_{args.side}" if args.side else args.mode
        path = servo.save_log(LOG_DIR / f"{prefix}_{time.strftime('%Y%m%d_%H%M%S')}.npz")
        _summary(servo, q0)
        print(f"MOVE J hold at measured pose. log: {path}")
        time.sleep(0.2)
        robot.disconnect()


if __name__ == "__main__":
    main()
