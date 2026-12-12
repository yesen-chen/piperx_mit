"""T10: check the PiperX cuRobo description (models/curobo_root) with ENPIRE's and ASPIRE's planners.

Every returned trajectory is replayed in the MuJoCo station model (which carries
the same collision spheres and the table box): endpoint <side>_grasp_site within
5 mm / 3 deg of the goal, every waypoint inside the servo joint limits, no
contacts, and the arm that was not asked to move stays put.

Runs in the piperx_mit venv (mujoco, portal, gymnasium); the planners run in
their own venvs as subprocesses: ENPIRE's serve_portal_motion_planner from
<enpire>/.venv and ASPIRE's cuRobo service from <aspire>/.venv-curobo.

Offline (GPU, no arms; planners on ports 28611/28118, never a robot port):
    python -m piperx_mit.curobo_check --offline enpire
    python -m piperx_mit.curobo_check --offline aspire

Real arms (a person runs this; one Enter per motion, Ctrl-C stops sending and
the servers hold the last target):
    python -m piperx_mit.curobo_check --real --move right
Rehearsal against fake servers (ports 21333/21334):
    python -m piperx_mit.curobo_check --real --rehearse --yes --move both

Goals start from hover (piperx_poses.json): the TCP moved +-amp along world x, y,
z with hover orientation, both arms up and inward, a TCP 2 cm below the table
top (must be refused) and the two TCPs crossed past each other (refused, or
planned without contact).
"""

import argparse
import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
DEFAULT_ENPIRE = REPO.parent / "third_party" / "ENPIRE"
DEFAULT_ASPIRE = REPO.parent / "third_party" / "ASPIRE"
ENPIRE_PORT, ASPIRE_PORT = 28611, 28118
REHEARSE_PORTS = (21333, 21334)
SIDES = ("left", "right")
POS_TOL, ROT_TOL_DEG, STILL_TOL = 0.005, 3.0, 1e-3
TABLE_PROBE = 0.02
CROSS = 0.03


def setup_env_vars(model):
    """The enpire/env.sh variables, all derived from --model.

    The planners must load the description that the trajectories are verified
    against, so a different value already in the environment is overridden.
    """
    from .enpire_check import PIPERX_DELTA_EE_ENV

    model = Path(model).resolve()
    root = model.parent / "curobo_root"
    values = {"CAP_TOP_CAMERA_BACKEND": os.environ.get("CAP_TOP_CAMERA_BACKEND", "realsense"),
              "YAM_STATION_CALIBRATED_XML_PATH": str(model),
              "ENPIRE_ROBOT_POSES_JSON": str(model.with_name("piperx_poses.json")),
              **PIPERX_DELTA_EE_ENV,
              "ENPIRE_YAM_MODEL_ROOT": str(root),
              "CAP_HARNESS_CUROBO_YAM_REAL_CONFIG": str(root / "curobo" / "yam_dual_isaacsim_physics_fixed_fingers.yml"),
              "CAP_HARNESS_CUROBO_YAM_REAL_SEGMENTATION_SPHERES":
                  str(root / "curobo" / "piperx_dual_segmentation_spheres.yml")}
    for key, value in values.items():
        old = os.environ.get(key)
        os.environ[key] = value
        print(f"  {key}={value}" + (f"  (overrides {old})" if old not in (None, value) else ""))


class Station:
    """MuJoCo station model: TCP FK, contacts, hover pose, table."""

    def __init__(self, model):
        import mujoco

        from .arm import Q_MAX, Q_MIN

        self.mj = mujoco
        self.m = mujoco.MjModel.from_xml_path(str(model))
        self.d = mujoco.MjData(self.m)
        self.q_min, self.q_max = Q_MIN, Q_MAX
        poses = json.loads(Path(model).with_name("piperx_poses.json").read_text())
        self.hover = {s: np.asarray(poses["HOVER_JOINT_POSE"][f"{s}_joint_pos"], float) for s in SIDES}
        for j in range(self.m.njnt):
            if self.m.jnt_type[j] == mujoco.mjtJoint.mjJNT_SLIDE:
                lo, hi = self.m.jnt_range[j]
                self.d.qpos[self.m.jnt_qposadr[j]] = hi if abs(hi) > abs(lo) else lo
        try:
            g = self.m.geom("play_table")
            self.table_top = float(g.pos[2] + g.size[2])
        except KeyError:
            self.table_top = None

    def _set(self, q):
        self.d.qpos[:6], self.d.qpos[8:14] = q["left"], q["right"]
        self.mj.mj_forward(self.m, self.d)

    def tcp(self, q):
        self._set(q)
        return {s: (self.d.site(f"{s}_grasp_site").xpos.copy(),
                    self.d.site(f"{s}_grasp_site").xmat.reshape(3, 3).copy()) for s in SIDES}

    def contacts(self, q):
        self._set(q)
        name = lambda g: self.m.geom(g).name or self.m.body(self.m.geom_bodyid[g]).name
        return [(name(c.geom1), name(c.geom2)) for c in self.d.contact[:self.d.ncon]]


def goals(st, amp):
    """[(name, {side: (pos, quat_xyzw)}, expect)] with expect 'plan' or 'refuse'."""
    from scipy.spatial.transform import Rotation

    hover = {s: (p, Rotation.from_matrix(R).as_quat()) for s, (p, R) in st.tcp(st.hover).items()}
    inward = {"left": -1.0, "right": 1.0}
    out = []
    for s in SIDES:
        for k, axis in enumerate("xyz"):
            for sign in (1, -1):
                p = hover[s][0].copy()
                p[k] += sign * amp
                out.append((f"{s} {'+' if sign > 0 else '-'}{axis}{amp * 100:.0f}cm", {s: (p, hover[s][1])}, "plan"))
    up = {s: (hover[s][0] + [0, 0, amp], hover[s][1]) for s in SIDES}
    out.append((f"both +z{amp * 100:.0f}cm", up, "plan"))
    inn = {s: (hover[s][0] + [0, inward[s] * amp, 0], hover[s][1]) for s in SIDES}
    out.append((f"both inward {amp * 100:.0f}cm", inn, "plan"))
    if st.table_top is not None:
        for s in SIDES:
            p = hover[s][0].copy()
            p[2] = st.table_top - TABLE_PROBE
            out.append((f"{s} tcp {TABLE_PROBE * 100:.0f}cm below table top", {s: (p, hover[s][1])}, "refuse"))
    mid = 0.5 * (hover["left"][0][1] + hover["right"][0][1])
    cross = {s: (np.array([hover[s][0][0], mid + inward[s] * CROSS, hover[s][0][2]]), hover[s][1]) for s in SIDES}
    out.append((f"crossed tcps ({CROSS * 100:.0f}cm past the midline)", cross, "refuse_or_clear"))
    return out


def verify(st, start, traj, targets):
    """Problems with a planned trajectory ({side: (N,6)}) against the station model; [] when fine."""
    from scipy.spatial.transform import Rotation

    bad = []
    n = len(traj["left"])
    for s in SIDES:
        if s not in targets and np.max(np.abs(traj[s] - start[s])) > STILL_TOL:
            bad.append(f"{s} was not asked to move but moved {np.degrees(np.max(np.abs(traj[s] - start[s]))):.2f} deg")
        if np.any(traj[s] < st.q_min) or np.any(traj[s] > st.q_max):
            bad.append(f"{s} leaves the servo joint limits")
    for i in range(n):
        hits = st.contacts({s: traj[s][i] for s in SIDES})
        if hits:
            bad.append(f"contact at waypoint {i}/{n}: {hits[:3]}")
            break
    end = st.tcp({s: traj[s][-1] for s in SIDES})
    for s, (p, quat) in targets.items():
        dp = np.linalg.norm(end[s][0] - p)
        dr = np.degrees((Rotation.from_matrix(end[s][1]) * Rotation.from_quat(quat).inv()).magnitude())
        if dp > POS_TOL or dr > ROT_TOL_DEG:
            bad.append(f"{s} endpoint off by {dp * 1000:.1f} mm / {dr:.1f} deg")
    return bad


def endpoint_report(st, traj, targets):
    end = st.tcp({s: traj[s][-1] for s in SIDES})
    return " ".join(f"{s}|dp|={np.linalg.norm(end[s][0] - p) * 1000:.1f}mm" for s, (p, _) in targets.items())


class EnpirePlanner:
    """ENPIRE's portal cuRobo planner (serve_portal_motion_planner, from ENPIRE's .venv) on a non-robot port."""

    def __init__(self, enpire, port):
        import portal

        python = Path(enpire) / ".venv" / "bin" / "python"
        self.proc = subprocess.Popen([str(python), "-m", "enpire.env.forge.experimental.serve_portal_motion_planner",
                                      "--port", str(port), "--robot-type", "yam"], cwd=str(enpire))
        t0 = time.monotonic()
        self.client = portal.Client(f"127.0.0.1:{port}")
        while True:
            if self.proc.poll() is not None:
                raise SystemExit(f"ENPIRE portal planner exited with {self.proc.returncode}")
            try:
                if self.client.health_check().result(timeout=5):
                    break
            except Exception:
                if time.monotonic() - t0 > 900:
                    raise SystemExit("ENPIRE portal planner did not come up")
                time.sleep(1.0)
        print(f"  ENPIRE planner up on :{port} in {time.monotonic() - t0:.0f} s")

    def plan(self, start, targets):
        side = "both" if len(targets) == 2 else next(iter(targets))
        kw = {"current_left_jp": np.asarray(start["left"], float), "current_right_jp": np.asarray(start["right"], float),
              "side": side, "left_gripper": 1.0, "right_gripper": 1.0, "robot_type": "yam"}
        for s, (p, quat) in targets.items():
            kw[f"target_{s}_pos"], kw[f"target_{s}_quat_xyzw"] = np.asarray(p, float), np.asarray(quat, float)
        r = self.client.plan_to_pose(kw).result()
        if r["status"] != "Success":
            return None, f"{r['status']}: {r.get('status_detail')}"
        traj = {s: np.asarray(r[f"{s}_positions"], float).reshape(-1, 6) for s in SIDES}
        n = max(len(t) for t in traj.values())
        for s in SIDES:
            if len(traj[s]) == 0:
                traj[s] = np.tile(start[s], (n, 1))
        return traj, f"Success, {n} waypoints, pos_err {r['position_error_m'] * 1000:.1f} mm"

    def close(self):
        self.client.close()
        self.proc.terminate()
        try:
            self.proc.wait(timeout=20)
        except subprocess.TimeoutExpired:
            self.proc.kill()


class AspireService:
    """ASPIRE's FastAPI cuRobo service (model=yam_real) from its .venv-curobo, on a non-robot port."""

    def __init__(self, aspire, port, scene_points=None):
        self.url = f"http://127.0.0.1:{port}"
        self.scene = scene_points
        python = Path(aspire) / ".venv-curobo" / "bin" / "python"
        self.proc = subprocess.Popen([str(python), "-m", "cap_harness.providers.curobo.service", "--port", str(port)],
                                     cwd=str(aspire), env={**os.environ, "CAP_HARNESS_LOG_LEVEL": "WARNING"})
        t0 = time.monotonic()
        while True:
            if self.proc.poll() is not None:
                raise SystemExit(f"ASPIRE cuRobo service exited with {self.proc.returncode}")
            try:
                urllib.request.urlopen(self.url + "/healthz", timeout=2).read()
                break
            except (urllib.error.URLError, ConnectionError):
                if time.monotonic() - t0 > 300:
                    raise SystemExit("ASPIRE cuRobo service did not come up")
                time.sleep(1.0)
        print(f"  ASPIRE service up on :{port} in {time.monotonic() - t0:.0f} s")

    @staticmethod
    def _np_b64(array):
        import base64
        import io

        with io.BytesIO() as buf:
            np.save(buf, np.ascontiguousarray(array), allow_pickle=False)
            return base64.b64encode(buf.getvalue()).decode("ascii")

    @staticmethod
    def _np_from_b64(text):
        import base64
        import io

        with io.BytesIO(base64.b64decode(text)) as buf:
            return np.load(buf, allow_pickle=False)

    def _post(self, path, body):
        req = urllib.request.Request(self.url + path, json.dumps(body).encode(), {"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=900) as resp:
                return json.loads(resp.read()), None
        except urllib.error.HTTPError as e:
            detail = e.read().decode(errors="replace")
            try:
                detail = json.loads(detail)["detail"]
                detail = detail.get("message", detail) if isinstance(detail, dict) else detail
            except (ValueError, KeyError):
                pass
            return None, f"HTTP {e.code}: {str(detail)[:300]}"

    def _context(self, start, scene=True):
        body = {"base_frame": "base_link", "model": "yam_real",
                "joint_positions": {s: [float(v) for v in start[s]] for s in SIDES},
                "joint_names": {s: [f"{s}_joint{k}" for k in range(1, 7)] for s in SIDES},
                "base_transforms": {s: np.eye(4).tolist() for s in SIDES},
                "end_effector_links": {s: f"{s}_grasp" for s in SIDES}}
        if scene and self.scene is not None:
            body["scene_points_base64"] = self._np_b64(self.scene.astype(np.float32))
        return body

    @staticmethod
    def _target(p, quat_xyzw):
        x, y, z, w = quat_xyzw
        return {"type": "pose", "position": [float(v) for v in p], "quaternion_wxyz": [float(w), float(x), float(y), float(z)]}

    def ik(self, start, side, target):
        # ASPIRE fa00f0e builds its IK solver without a scene model, so /ik with
        # scene points fails with HTTP 500 for YAM's own config too.
        body = {**self._context(start, scene=False), "arm": side, "target": self._target(*target)}
        r, err = self._post("/ik", body)
        return (None, err) if r is None else (np.asarray(r["joint_positions"], float), "ok")

    def plan(self, start, targets):
        if len(targets) == 2:
            body = {**self._context(start), "targets": {s: self._target(*t) for s, t in targets.items()}}
            r, err = self._post("/plan_synchronized", body)
            if r is None:
                return None, err
            traj = {s: self._np_from_b64(r["joint_positions_base64"][s]).reshape(-1, 6) for s in SIDES}
        else:
            (side, target), = targets.items()
            r, err = self._post("/plan", {**self._context(start), "arm": side, "target": self._target(*target)})
            if r is None:
                return None, err
            traj = {side: self._np_from_b64(r["joint_positions_base64"]).reshape(-1, 6)}
            other = "right" if side == "left" else "left"
            traj[other] = np.tile(start[other], (len(traj[side]), 1))
        return traj, f"Success, {len(traj['left'])} waypoints, dt {r['dt_s']:.3f} s"

    def close(self):
        self.proc.terminate()
        try:
            self.proc.wait(timeout=20)
        except subprocess.TimeoutExpired:
            self.proc.kill()


def table_points(st, step=0.01):
    """The table top as a depth-like point cloud (ASPIRE has no URDF obstacles, only observed points)."""
    g = st.m.geom("play_table")
    xs = np.arange(g.pos[0] - g.size[0], g.pos[0] + g.size[0], step)
    ys = np.arange(g.pos[1] - g.size[1], g.pos[1] + g.size[1], step)
    X, Y = np.meshgrid(xs, ys)
    return np.column_stack([X.ravel(), Y.ravel(), np.full(X.size, st.table_top)])


def run_offline(st, planner, amp):
    failures = 0
    for name, targets, expect in goals(st, amp):
        t0 = time.monotonic()
        traj, msg = planner.plan(st.hover, targets)
        dt = time.monotonic() - t0
        if traj is None:
            ok = expect != "plan"
            print(f"[{'ok ' if ok else 'BAD'}] {name}: refused ({msg}) [{dt:.1f} s]")
        else:
            bad = verify(st, st.hover, traj, targets)
            if expect == "refuse":
                bad.append("expected a refusal")
            elif expect == "refuse_or_clear":
                bad = [b for b in bad if "endpoint" not in b]
            ok = not bad
            print(f"[{'ok ' if ok else 'BAD'}] {name}: {msg}, {endpoint_report(st, traj, targets)} [{dt:.1f} s]")
            for b in bad:
                print(f"        {b}")
        failures += not ok
    if isinstance(planner, AspireService):
        for s in SIDES:
            name, targets = next((n, t) for n, t, _ in goals(st, amp) if n.startswith(f"{s} +z"))
            q, msg = planner.ik(st.hover, s, targets[s])
            if q is None:
                print(f"[BAD] ik {name}: {msg}")
                failures += 1
                continue
            start = {**st.hover, s: q}
            bad = verify(st, st.hover, {k: v[None] for k, v in start.items()}, targets)
            print(f"[{'BAD' if bad else 'ok '}] ik {name}: q_deg={np.round(np.degrees(q), 1).tolist()}")
            for b in bad:
                print(f"        {b}")
            failures += bool(bad)
    if st.table_top is None:
        print("note: no table in station/piperx_dual.yaml yet; the below-the-table checks were skipped")
    print("ALL OK" if failures == 0 else f"{failures} check(s) failed")
    return failures


def ask(msg, yes):
    if yes:
        print(msg)
    else:
        input(msg + " Enter to go, Ctrl-C to stop... ")


def retime(traj, vmax, hz):
    """Waypoints re-spaced so no joint moves faster than vmax (rad/s) at the env rate."""
    q = np.hstack([traj["left"], traj["right"]])
    out = [q[0]]
    for a, b in zip(q[:-1], q[1:]):
        n = max(1, int(np.ceil(np.max(np.abs(b - a)) / (vmax / hz))))
        out.extend(a + (b - a) * (i / n) for i in range(1, n + 1))
    out = np.asarray(out)
    return {"left": out[:, :6], "right": out[:, 6:]}


def run_real(st, planner, args):
    from scipy.spatial.transform import Rotation

    sys.path.insert(0, args.enpire)
    from enpire.env.forge.robot.yam import yam_real_env
    from enpire.env.forge.robot.yam.yam_real_env import YamRealEnv

    from .enpire_check import check_delta_ee_switches, side_state

    check_delta_ee_switches(YamRealEnv)
    if args.rehearse:
        yam_real_env.LEFT_FOLLOWER_PORT, yam_real_env.RIGHT_FOLLOWER_PORT = REHEARSE_PORTS
    print(f"  ports left={yam_real_env.LEFT_FOLLOWER_PORT} right={yam_real_env.RIGHT_FOLLOWER_PORT}"
          f"{' (rehearsal)' if args.rehearse else ' (REAL servers)'}")
    move = set(SIDES) if args.move == "both" else {args.move}
    tag = "+".join(s for s in SIDES if s in move)
    all_goals = goals(st, args.amp)
    moves = [(n, t) for n, t, e in all_goals if e == "plan" and set(t) == move]
    probes = [(n, t) for n, t, e in all_goals if e != "plan" and set(t) <= move]
    hover_tcp = {s: (p, Rotation.from_matrix(R).as_quat()) for s, (p, R) in st.tcp(st.hover).items()}

    ask("Connect: both servers switch to float (kp=kd=0) until hover reset.", args.yes)
    env = YamRealEnv(control_mode="joint_position", policy_control_freq=args.hz, enable_cameras=False,
                     enabled_camera_names=(), reset_max_joint_velocity=args.vmax)
    try:
        ask(f"Reset to hover (both arms, ~{args.vmax} rad/s).", args.yes)
        env.reset(options={"alias": "hover"})
        commanded = {s: st.hover[s].copy() for s in SIDES}
        for name, targets in probes:
            traj, msg = planner.plan(commanded, targets)
            if traj is None:
                print(f"[{tag}] {name}: refused ({msg}), as expected; nothing sent")
            else:
                bad = verify(st, commanded, traj, targets)
                print(f"[{tag}] {name}: planned ({msg}); never executed. "
                      f"{'contact-free in the model' if not any('contact' in b for b in bad) else bad}")
        for name, targets in moves:
            for leg, goal in ((name, targets), (f"back to hover after {name}", {s: hover_tcp[s] for s in targets})):
                traj, msg = planner.plan(commanded, goal)
                if traj is None:
                    print(f"[{tag}] {leg}: refused ({msg}); stopping")
                    return
                bad = verify(st, commanded, traj, goal)
                print(f"[{tag}] {leg}: {msg}, model {endpoint_report(st, traj, goal)}")
                if bad:
                    for b in bad:
                        print(f"        {b}")
                    print("        not executing; stopping")
                    return
                slow = retime(traj, args.vmax, args.hz)
                ask(f"{leg}: {len(slow['left'])} steps, {len(slow['left']) / args.hz:.1f} s at <= {args.vmax} rad/s.",
                    args.yes)
                state = side_state(env)
                for i in range(len(slow["left"])):
                    env.step({**{f"{s}_joint_pos": slow[s][i].astype(np.float32) for s in SIDES},
                              **{f"{s}_gripper_pos": state[s]["gripper_pos"] for s in SIDES}})
                for _ in range(int(0.5 * args.hz)):
                    env.step({**{f"{s}_joint_pos": slow[s][-1].astype(np.float32) for s in SIDES},
                              **{f"{s}_gripper_pos": state[s]["gripper_pos"] for s in SIDES}})
                commanded = {s: slow[s][-1].copy() for s in SIDES}
                now = side_state(env)
                for s, (p, _) in goal.items():
                    meas = np.asarray(now[s]["ee_pos"], float)
                    print(f"[{s}]   target_mm={np.round(np.asarray(p) * 1000, 1).tolist()} "
                          f"measured_mm={np.round(meas * 1000, 1).tolist()} "
                          f"|d|={np.linalg.norm(meas - p) * 1000:.1f} mm (static sag included)")
        print("done; servers hold the last target (Ctrl-C each server to MOVE J hold)")
    except KeyboardInterrupt:
        print("\nstopped; servers hold the last target")
    finally:
        env.close()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--offline", choices=["enpire", "aspire"], help="GPU planning checks, no arms")
    mode.add_argument("--real", action="store_true", help="plan with ENPIRE and execute on the arms")
    ap.add_argument("--move", choices=["left", "right", "both"], default="right", help="--real only")
    ap.add_argument("--amp", type=float, default=None, help="m; default 0.05 offline, 0.03 real")
    ap.add_argument("--vmax", type=float, default=0.3, help="--real: joint speed cap, rad/s")
    ap.add_argument("--hz", type=float, default=30.0)
    ap.add_argument("--model", default=str(REPO / "models" / "piperx_station.xml"))
    ap.add_argument("--enpire", default=str(DEFAULT_ENPIRE))
    ap.add_argument("--aspire", default=str(DEFAULT_ASPIRE))
    ap.add_argument("--rehearse", action="store_true", help=f"--real against fake servers on {REHEARSE_PORTS}")
    ap.add_argument("--yes", action="store_true", help="no Enter prompts; only with --rehearse")
    args = ap.parse_args(argv)
    if args.yes and not args.rehearse:
        raise SystemExit("--yes is only allowed with --rehearse")
    if args.amp is None:
        args.amp = 0.03 if args.real else 0.05

    setup_env_vars(args.model)
    st = Station(args.model)
    if args.offline == "aspire":
        planner = AspireService(args.aspire, ASPIRE_PORT, None if st.table_top is None else table_points(st))
    else:
        planner = EnpirePlanner(args.enpire, ENPIRE_PORT)
    try:
        if args.real:
            run_real(st, planner, args)
        else:
            sys.exit(1 if run_offline(st, planner, args.amp) else 0)
    finally:
        planner.close()


if __name__ == "__main__":
    main()
