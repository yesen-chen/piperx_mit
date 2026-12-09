"""Drive a running piperx_mit.server like ENPIRE's FollowerRobotClient does.

Streams command_joint_state at 30 Hz: a small sine on one joint around the
current pose, with YAM default gains (mapped to PiperX defaults by the server).
Prints tracking error, then leaves the arm holding the start pose.
"""

import argparse
import time

import numpy as np

YAM_KP = np.array([80.0, 80.0, 80.0, 40.0, 10.0, 10.0, 20.0])
YAM_KD = np.array([5.0, 5.0, 5.0, 1.5, 1.5, 1.5, 0.5])


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=11333)
    ap.add_argument("--joint", type=int, default=1, help="1..6")
    ap.add_argument("--amp-deg", type=float, default=5.0)
    ap.add_argument("--period", type=float, default=4.0)
    ap.add_argument("--duration", type=float, default=20.0)
    ap.add_argument("--rate", type=float, default=30.0)
    args = ap.parse_args(argv)

    import portal
    client = portal.Client(f"{args.host}:{args.port}")
    q0 = np.asarray(client.get_joint_pos().result(), float)
    print(f"start (deg) {np.round(np.degrees(q0[:6]), 1).tolist()}  gripper {q0[6]:.2f}")
    print(f"health {client.get_health().result()}")
    j, amp = args.joint - 1, np.radians(args.amp_deg)
    errs, t0 = [], time.monotonic()
    try:
        while (t := time.monotonic() - t0) < args.duration:
            target = q0.copy()
            target[j] += amp * np.sin(2 * np.pi * t / args.period)
            client.command_joint_state({"pos": target, "kp": YAM_KP, "kd": YAM_KD}).result()
            obs = client.get_observations().result()
            errs.append(obs["joint_pos"] - target[:6])
            time.sleep(1.0 / args.rate)
    finally:
        client.command_joint_state({"pos": q0, "kp": YAM_KP, "kd": YAM_KD}).result()
        time.sleep(1.0)
    e = np.degrees(np.abs(np.array(errs)))
    print(f"tracking |error| deg  mean {np.round(e.mean(0), 2).tolist()}  max {np.round(e.max(0), 2).tolist()}")
    print(f"health {client.get_health().result()}")
    client.close()


if __name__ == "__main__":
    main()
