"""Identify the end-of-arm payload and per-joint gravity scales, write tools/NAME.json.

Run once after every change at the wrist (camera, bracket, soft fingers):

    python -m piperx_mit.gravity_id --tool gripper_d405

Around the current pose the arm visits 14 poses (J2/J3 grid, J4/J5/J6 turned so
every component of the payload COM shows up in some joint). Each pose is
approached from both sides and the two readings averaged to cancel static
friction. The holding torque on J2..J6 is fitted as

    tau_j = g_arm_j(q) + Y_j(q) @ [m, m*cx, m*cy, m*cz]

with g_arm the CAD arm + official gripper and (m, c) the payload relative to the
official gripper, c in the link6 frame. Per-joint arm scales or offsets are not
fitted: over a pose spread the arm can safely reach they are nearly collinear
with the payload mass and make it unreliable. The tool file's `scale` can be
trimmed by hand after a `feel float` check.

method=mit (default): hold each pose in MIT; at rest the needed torque is
    t_ff + kp*(p_des - q), in the same units the servo commands.
method=movej: hold each pose in MOVE J and read motor torque feedback.
"""

import argparse
import time

import numpy as np

from .arm import (LIMIT_MARGIN, Q_MAX, Q_MIN, Limits, PiperXMIT, hold_movej, open_robot,
                  read_state, wait_motion_done)
from .gravity import TOOLS_DIR, Tool, arm_gravity, payload_regressor
from .side import add_side_args, resolve_side

ID_KP = [10, 40, 30, 15, 10, 6]
ID_KD = [0.5, 1.5, 1.2, 0.4, 0.3, 0.2]
FIT_JOINTS = [1, 2, 3, 4, 5]  # J1 axis is vertical: no gravity torque
SCALE_JOINTS = [1, 2]  # wrist errors are left to the link6 payload, which keeps it identifiable
WRIST = ((0.6, 0.5, 0.0), (-0.6, -0.5, np.pi / 2), (0.0, 0.3, -np.pi / 2))


def pose_grid(center, span=1.0):
    """Deterministic poses around center, clipped inside the joint limits, travel-ordered."""
    c = np.asarray(center, float)
    a, b = 0.25 * span, 0.30 * span
    grid = [(-a, -b), (a, -b), (-a, b), (a, b), (0, -b), (0, b), (-a, 0), (a, 0), (0, 0)]
    offsets = [np.zeros(6)]
    for k, (d2, d3) in enumerate(grid):
        wrists = [WRIST[k % 3]] + ([WRIST[(k + 1) % 3]] if k < 4 else [])
        for d4, d5, d6 in wrists:
            offsets.append(np.array([0.0, d2, d3, d4 * span, d5 * span, d6 * span]))
    margin = LIMIT_MARGIN + np.radians(3.0)
    poses = [np.clip(c + d, Q_MIN + margin, Q_MAX - margin) for d in offsets]
    order, left = [0], list(range(1, len(poses)))
    while left:
        last = poses[order[-1]]
        j = min(left, key=lambda i: np.abs(poses[i] - last).max())
        order.append(j)
        left.remove(j)
    return [poses[i] for i in order]


def fit(qs, taus, openings=None):
    """LSQ of tau - g_arm = Y @ theta over joints 2..6.

    Returns theta (4,), rms_cad_only (6,), rms_fit (6,), cond (float).
    """
    qs, taus = np.asarray(qs, float), np.asarray(taus, float)
    openings = np.zeros(len(qs)) if openings is None else np.asarray(openings, float)
    G = np.array([arm_gravity(q, o) for q, o in zip(qs, openings)])
    Ys = np.array([payload_regressor(q) for q in qs])
    A = Ys[:, FIT_JOINTS].reshape(-1, 4)
    y = (taus - G)[:, FIT_JOINTS].reshape(-1)
    theta, *_ = np.linalg.lstsq(A, y, rcond=None)
    pred = G + np.einsum("nij,j->ni", Ys, theta)
    rms_cad = np.sqrt(((taus - G) ** 2).mean(0))
    rms_fit = np.sqrt(((taus - pred) ** 2).mean(0))
    return theta, rms_cad, rms_fit, float(np.linalg.cond(A))


def feedback_sign(qs, taus):
    """Per-joint sign making measured torque correlate positively with the CAD model."""
    g = np.array([arm_gravity(q) for q in qs])
    taus = np.asarray(taus, float)
    sign = np.ones(6)
    for j in FIT_JOINTS:
        if np.ptp(g[:, j]) > 0.3 and np.dot(g[:, j] - g[:, j].mean(), taus[:, j] - taus[:, j].mean()) < 0:
            sign[j] = -1.0
    return sign


# ------------------------------------------------------------- collection


def _settle_mit(servo, timeout=4.0, quiet=0.01, hold_s=0.5):
    t0, t_ok = time.monotonic(), None
    while time.monotonic() - t0 < timeout and servo.running:
        if np.abs(servo.dq_fd).max() < quiet:
            t_ok = t_ok or time.monotonic()
            if time.monotonic() - t_ok >= hold_s:
                return True
        else:
            t_ok = None
        time.sleep(0.01)
    return False


def _sample_mit(servo, seconds=0.5):
    i0 = len(servo.log)
    time.sleep(seconds)
    rows = list(servo.log)[i0:]
    q = np.array([r["q"] for r in rows])
    need = np.array([r["kp"] * (r["p_des"] - r["q"]) + r["tau_g"] for r in rows])
    fb = np.array([r["tau"] for r in rows])
    grip = np.array([r["gripper"] for r in rows], float)
    g = float(np.nanmean(grip)) if np.isfinite(grip).any() else 0.0
    return q.mean(0), need.mean(0), fb.mean(0), g


def _fmt(v):
    return " ".join(f"{x:+6.2f}" for x in v)


def collect_mit(robot, gripper, poses, tool, delta=0.04):
    servo = PiperXMIT(robot, gripper, tool=tool, kp=ID_KP, kd=ID_KD, ramp_s=0.8,
                      limits=Limits(max_joint_vel=0.4))
    servo.start()
    out = []
    nudge = delta * np.r_[0, 1, 1, 1, 1, 1]
    try:
        time.sleep(1.0)
        for n, p in enumerate(poses):
            reads = []
            for s in (+1, -1):
                servo.set_target(p + s * nudge)
                _settle_mit(servo)
                servo.set_target(p)
                _settle_mit(servo)
                reads.append(_sample_mit(servo))
                if not servo.running:
                    raise RuntimeError(f"servo stopped: {servo.trip_reason}")
            q, need, fb, grip = (np.mean([r[i] for r in reads], 0) for i in range(4))
            out.append((q, need, fb, float(grip)))
            print(f"pose {n + 1}/{len(poses)}  needed [{_fmt(need)}]  feedback [{_fmt(fb)}]", flush=True)
        servo.set_target(poses[0])
        _settle_mit(servo)
    finally:
        servo.stop("gravity_id done")
    return out


def collect_movej(robot, gripper, poses, delta=0.04, speed_percent=15):
    out = []
    nudge = delta * np.r_[0, 1, 1, 1, 1, 1]
    for n, p in enumerate(poses):
        reads = []
        for s in (+1, -1):
            hold_movej(robot, p + s * nudge, speed_percent)
            wait_motion_done(robot)
            hold_movej(robot, p, speed_percent)
            wait_motion_done(robot)
            time.sleep(0.5)
            samples = []
            for _ in range(25):
                samples.append(read_state(robot, gripper))
                time.sleep(0.02)
            grip = np.array([x.gripper_m for x in samples], float)
            reads.append((np.mean([x.q for x in samples], 0), np.mean([x.tau for x in samples], 0),
                          float(np.nanmean(grip)) if np.isfinite(grip).any() else 0.0))
        q, tau, grip = (np.mean([r[i] for r in reads], 0) for i in range(3))
        out.append((q, tau, tau, float(grip)))
        print(f"pose {n + 1}/{len(poses)}  feedback [{_fmt(tau)}]", flush=True)
    hold_movej(robot, poses[0], speed_percent)
    wait_motion_done(robot)
    return out


# ------------------------------------------------------------------- main


def identify(robot, gripper, *, name, method="mit", span=1.0, base_tool="gripper", yes=False):
    st = read_state(robot, gripper)
    if st is None:
        raise RuntimeError("no joint feedback")
    poses = pose_grid(st.q, span)
    print(f"{len(poses)} poses around (deg) {np.round(np.degrees(st.q), 1).tolist()}; "
          f"per-joint sweep (deg) {np.round(np.degrees(np.ptp(poses, 0)), 1).tolist()}")
    if not yes:
        input("Clear the swept space, keep a hand near the arm. Enter to start, Ctrl-C to abort... ")
    if method == "mit":
        data = collect_mit(robot, gripper, poses, Tool.load(base_tool))
    else:
        data = collect_movej(robot, gripper, poses)
    qs = np.array([d[0] for d in data])
    need = np.array([d[1] for d in data])
    fb = np.array([d[2] for d in data])
    grips = np.clip([d[3] for d in data], 0.0, 0.1)

    sign = feedback_sign(qs, fb)
    target = need if method == "mit" else fb * sign
    theta, rms_cad, rms_fit, cond = fit(qs, target, grips)
    ratio = [float(np.dot(target[:, j], sign[j] * fb[:, j]) / max(np.dot(fb[:, j], fb[:, j]), 1e-9))
             for j in range(6)]
    tool = Tool(name=name, payload=theta, feedback_sign=sign)
    if (TOOLS_DIR / f"{name}.json").exists():
        tool.tcp = Tool.load(name).tcp
    tool.info = {
        "identified": time.strftime("%Y-%m-%d %H:%M:%S"),
        "method": method,
        "poses": len(poses),
        "rms_cad_only_nm": np.round(rms_cad, 3).tolist(),
        "rms_fit_nm": np.round(rms_fit, 3).tolist(),
        "regressor_cond": round(cond, 1),
        "needed_over_feedback": np.round(ratio, 3).tolist(),
    }
    path = tool.save()
    print(f"\npayload vs official gripper: m={tool.mass_kg:+.3f} kg  com(link6)={np.round(tool.com_m, 4).tolist()} m")
    print(f"rms CAD only {np.round(rms_cad, 3).tolist()} N m")
    print(f"rms fit      {np.round(rms_fit, 3).tolist()} N m")
    print(f"feedback sign {sign.astype(int).tolist()}  needed/feedback {np.round(ratio, 2).tolist()}")
    if rms_fit[FIT_JOINTS].max() > 0.15:
        print("WARNING: residual >0.15 N m on some joint: the arm itself may differ from CAD. "
              "Check with `feel float` and trim `scale` in the tool file if needed.")
    print(f"saved {path}")
    return tool


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_side_args(ap, tool=False)
    ap.add_argument("--tool", help="name to save under piperx_mit/tools/ "
                    "(required, or gripper_d405_<side> with --side)")
    ap.add_argument("--method", choices=["mit", "movej"], default="mit")
    ap.add_argument("--span", type=float, default=1.0, help="scale the pose excursions")
    ap.add_argument("--base-tool", default="gripper", help="feedforward while measuring (mit)")
    ap.add_argument("--fake", action="store_true", help="offline simulator with a 100 g payload")
    ap.add_argument("--yes", action="store_true")
    args = resolve_side(ap.parse_args(argv), tool_required=True)
    print(f"side={args.side} channel={args.channel} -> tools/{args.tool}.json", flush=True)
    if args.fake:
        from .sim import FakeRobot
        robot = FakeRobot(true_payload=[0.1, 0.1 * 0.03, 0.0, 0.1 * 0.06])
        gripper = robot.init_effector(None)
    else:
        robot, gripper = open_robot(args.channel)
    try:
        identify(robot, gripper, name=args.tool, method=args.method, span=args.span,
                 base_tool=args.base_tool, yes=args.yes)
    except KeyboardInterrupt:
        st = read_state(robot, gripper)
        if st is not None:
            hold_movej(robot, st.q)
        print("aborted; MOVE J hold at measured pose")
    finally:
        time.sleep(0.2)
        robot.disconnect()


if __name__ == "__main__":
    main()
