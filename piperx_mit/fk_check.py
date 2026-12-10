"""Read-only FK check: station model vs firmware flange pose, per arm.

Never enables, disables or commands the arm; it only listens on the CAN bus.
Run it while a server holds the arm, or while the arm sits in a MOVE J hold.

    python -m piperx_mit.fk_check --side left            # one arm
    python -m piperx_mit.fk_check --both                 # both arms + fingertip distance
    python -m piperx_mit.fk_check --both --watch         # refresh until Ctrl-C

Every pose is labelled with its frame:
  flange fw     firmware get_flange_pose, arm base frame
  flange model  <side>_flange_site, arm base frame (should match flange fw)
  grasp  model  <side>_grasp_site, station world frame; tag says tcp(urdf),
                tcp(measured) or flange (tool file has no tcp section)
"""

import argparse
import re
import time
from pathlib import Path

import mujoco
import numpy as np

from .arm import connect_passive
from .gravity import _rpy
from .side import SIDES, add_side_args, resolve_side

DEFAULT_MODEL = Path(__file__).resolve().parents[1] / "models" / "piperx_station.xml"


def grasp_labels(xml_path):
    head = Path(xml_path).read_text().split("-->", 1)[0]
    return {s: m.group(1) for s in SIDES
            for m in [re.search(rf"{s}: tool=\S+ grasp_site=(\S+)", head)] if m}


def rpy_deg(R):
    pitch = np.arcsin(-np.clip(R[2, 0], -1, 1))
    return np.degrees([np.arctan2(R[2, 1], R[2, 2]), pitch, np.arctan2(R[1, 0], R[0, 0])])


def rot_err_deg(Ra, Rb):
    return float(np.degrees(np.arccos(np.clip((np.trace(Ra.T @ Rb) - 1) / 2, -1, 1))))


def fmt(p, R):
    return (f"xyz_mm={np.round(np.asarray(p) * 1000, 1).tolist()}  "
            f"rpy_deg={np.round(rpy_deg(R), 1).tolist()}")


def read_fw(robot, samples):
    """Mean joint angles and the latest firmware flange pose (base frame)."""
    qs, fp = [], None
    t_end = time.monotonic() + 2.0
    while len(qs) < samples and time.monotonic() < t_end:
        ja, f = robot.get_joint_angles(), robot.get_flange_pose()
        if ja is not None and f is not None:
            qs.append(np.array(ja.msg, float))
            fp = np.array(f.msg, float)
        time.sleep(0.01)
    if not qs:
        raise RuntimeError("no joint/flange feedback; is the arm powered and the CAN name right?")
    return np.mean(qs, axis=0), fp


class StationFK:
    def __init__(self, xml_path):
        self.model = mujoco.MjModel.from_xml_path(str(xml_path))
        self.data = mujoco.MjData(self.model)
        self.labels = grasp_labels(xml_path)

    def frames(self, side, q):
        start = 0 if side == "left" else 8
        self.data.qpos[start:start + 6] = q
        mujoco.mj_kinematics(self.model, self.data)

        def pose(kind, name):
            obj = getattr(self.data, kind)(name)
            return obj.xmat.reshape(3, 3).copy(), obj.xpos.copy()

        Rb, pb = pose("body", f"{side}_arm")
        Rf, pf = pose("site", f"{side}_flange_site")
        Rg, pg = pose("site", f"{side}_grasp_site")
        return {"base": (Rb, pb), "flange_base": (Rb.T @ Rf, Rb.T @ (pf - pb)), "grasp_world": (Rg, pg)}


def check_side(fk, side, robot, samples):
    q, fp = read_fw(robot, samples)
    f = fk.frames(side, q)
    Rm, pm = f["flange_base"]
    Rg, pg = f["grasp_world"]
    print(f"[{side}] q_deg={np.round(np.degrees(q), 1).tolist()}")
    if fp is not None:
        Rfw, pfw = _rpy(*fp[3:]), fp[:3]
        print(f"[{side}] flange fw     (base)  {fmt(pfw, Rfw)}")
        print(f"[{side}] flange model  (base)  {fmt(pm, Rm)}")
        print(f"[{side}] flange model-fw       dp_mm={np.round((pm - pfw) * 1000, 1).tolist()}  "
              f"|dp|={np.linalg.norm(pm - pfw) * 1000:.1f} mm  dR={rot_err_deg(Rm, Rfw):.2f} deg")
    print(f"[{side}] grasp  model  (world) {fmt(pg, Rg)}  [{fk.labels.get(side, '?')}]")
    return pg


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_side_args(ap, tool=False)
    ap.add_argument("--both", action="store_true", help="read can_left and can_right")
    ap.add_argument("--model", default=str(DEFAULT_MODEL), help="station XML (what ENPIRE loads)")
    ap.add_argument("--samples", type=int, default=20)
    ap.add_argument("--watch", action="store_true", help="repeat every 0.5 s until Ctrl-C")
    args = ap.parse_args(argv)
    if args.both:
        sides = [(s, SIDES[s]["channel"]) for s in ("left", "right")]
    else:
        args = resolve_side(args)
        sides = [(args.side or "left", args.channel)]
    fk = StationFK(args.model)
    print(f"model {args.model}  (read-only: no enable / command is sent)")
    robots = []
    try:
        for side, channel in sides:
            robots.append((side, connect_passive(channel)))
        while True:
            tips = {side: check_side(fk, side, robot, args.samples) for side, robot in robots}
            if len(tips) == 2:
                d = tips["left"] - tips["right"]
                print(f"[both] grasp left-right (world) d_mm={np.round(d * 1000, 1).tolist()}  "
                      f"|d|={np.linalg.norm(d) * 1000:.1f} mm  (fingertip touch check: want < 10 mm)")
            if not args.watch:
                break
            print()
            time.sleep(0.5)
    except KeyboardInterrupt:
        pass
    finally:
        for _, robot in robots:
            robot.disconnect()


if __name__ == "__main__":
    main()
