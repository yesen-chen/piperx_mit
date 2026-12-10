"""Slow MOVE J to the folded zero pose, where the arm rests on its own stops.

Power the arm off only from here. This tool never disables the joints.

    python -m piperx_mit.park [--speed 10]
"""

import argparse
import time

import numpy as np

from .arm import hold_movej, open_robot, read_state, wait_motion_done
from .side import add_side_args, resolve_side

PARK_Q = np.zeros(6)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_side_args(ap, tool=False)
    ap.add_argument("--speed", type=int, default=10, help="MOVE J speed percent")
    ap.add_argument("--yes", action="store_true")
    args = resolve_side(ap.parse_args(argv))
    print(f"park side={args.side} channel={args.channel}")
    robot, gripper = open_robot(args.channel)
    try:
        st = read_state(robot, gripper)
        print(f"from (deg) {np.round(np.degrees(st.q), 1).tolist()} to {PARK_Q.tolist()}")
        if not args.yes:
            input("Path clear? Enter to park, Ctrl-C to abort... ")
        hold_movej(robot, PARK_Q, args.speed)
        ok = wait_motion_done(robot, timeout=60.0)
        st = read_state(robot, gripper)
        print(f"{'parked' if ok else 'not confirmed'} at (deg) {np.round(np.degrees(st.q), 2).tolist()}; "
              "joints still enabled in MOVE J hold")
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
