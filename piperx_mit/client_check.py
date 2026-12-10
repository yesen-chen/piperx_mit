"""Drive running piperx_mit.server(s) like ENPIRE's FollowerRobotClient does.

Streams command_joint_state at 30 Hz: a small sine on one joint around the
current pose, with YAM default gains (mapped to PiperX defaults by the server).
Prints tracking error, then leaves the arm holding the start pose.

--both drives the left (11333) and right (11334) servers in three segments:
left only, right only, both together. While one arm is driven the other is
commanded to hold its start pose, and its drift is reported: anything beyond
the static hold error means the arms are cross-wired.
"""

import argparse
import time

import numpy as np

from .side import SIDES

YAM_KP = np.array([80.0, 80.0, 80.0, 40.0, 10.0, 10.0, 20.0])
YAM_KD = np.array([5.0, 5.0, 5.0, 1.5, 1.5, 1.5, 0.5])


def _deg(v):
    return np.round(np.degrees(v), 2).tolist()


def _run(clients, starts, driven, args):
    """Stream targets to every client; sine on `driven` sides, hold on the rest."""
    j, amp = args.joint - 1, np.radians(args.amp_deg)
    errs = {s: [] for s in clients}
    t0 = time.monotonic()
    try:
        while (t := time.monotonic() - t0) < args.duration:
            for side, client in clients.items():
                target = starts[side].copy()
                if side in driven:
                    target[j] += amp * np.sin(2 * np.pi * t / args.period)
                client.command_joint_state({"pos": target, "kp": YAM_KP, "kd": YAM_KD}).result()
                obs = client.get_observations().result()
                errs[side].append(obs["joint_pos"] - target[:6])
            time.sleep(1.0 / args.rate)
    finally:
        for side, client in clients.items():
            client.command_joint_state({"pos": starts[side], "kp": YAM_KP, "kd": YAM_KD}).result()
        time.sleep(1.0)
    return {s: np.abs(np.array(e)) for s, e in errs.items()}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--side", choices=sorted(SIDES), help="use that side's port")
    ap.add_argument("--port", type=int, help="default 11333, or the --side port")
    ap.add_argument("--both", action="store_true", help="drive left and right servers (see above)")
    ap.add_argument("--joint", type=int, default=1, help="1..6")
    ap.add_argument("--amp-deg", type=float, default=5.0)
    ap.add_argument("--period", type=float, default=4.0)
    ap.add_argument("--duration", type=float, default=20.0, help="seconds per segment")
    ap.add_argument("--rate", type=float, default=30.0)
    args = ap.parse_args(argv)

    import portal

    if args.both:
        ports = {s: SIDES[s]["port"] for s in ("left", "right")}
    else:
        side = args.side or "arm"
        ports = {side: args.port or (SIDES[args.side]["port"] if args.side else 11333)}
    clients = {s: portal.Client(f"{args.host}:{p}") for s, p in ports.items()}
    starts = {}
    for side, client in clients.items():
        starts[side] = np.asarray(client.get_joint_pos().result(), float)
        print(f"[{side} :{ports[side]}] start (deg) {_deg(starts[side][:6])}  gripper {starts[side][6]:.2f}")
        print(f"[{side}] health {client.get_health().result()}")

    segments = [("left",), ("right",), ("left", "right")] if args.both else [tuple(clients)]
    for driven in segments:
        if args.both:
            print(f"\n--- driving {' + '.join(driven)}, J{args.joint} {args.amp_deg} deg ---", flush=True)
        errs = _run(clients, starts, driven, args)
        for side, e in errs.items():
            role = "tracking" if side in driven else "idle hold"
            print(f"[{side}] {role} |error| deg  mean {np.round(np.degrees(e.mean(0)), 2).tolist()}  "
                  f"max {np.round(np.degrees(e.max(0)), 2).tolist()}")

    for side, client in clients.items():
        print(f"[{side}] health {client.get_health().result()}")
        client.close()


if __name__ == "__main__":
    main()
