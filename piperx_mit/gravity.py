"""PiperX static gravity torques in URDF joint coordinates (base Z up).

Arm and official gripper masses come from AgileX piper_x_description
(piper_ros humble_beta1), the same data as piperx_control/model.py.
A tool file adds an identified payload on link6 plus per-joint arm scales.
"""

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

G = 9.80665
TOOLS_DIR = Path(__file__).resolve().parent / "tools"

# (origin xyz, origin rpy, axis, mass kg, com xyz in child frame)
# Six revolute links, gripper base (fixed on link6), two prismatic fingers.
_BODIES = (
    ((0, 0, 0.123), (0, 0, 0), (0, 0, 1), 0.71, (0.00065, 0.00006, -0.00325)),
    ((0, 0, 0), (1.5708, -0.13586, 3.1416), (0, 0, 1), 1.16, (0.21854, -0.00853, 0.00234)),
    ((0.28503, 0, 0), (0, 0, 2.8377), (0, 0, 1), 0.67, (0.20190, -0.00415, -0.00114)),
    ((0.27264, 0, 0), (0, 0, 0.075129), (0, 0, 1), 0.4, (0.06593, -0.04751, -0.00274)),
    ((0.076857, 0.00062395, 0), (-1.5708, 0, 0), (0, 0, 1), 0.35, (0.00005, 0, -0.00417)),
    ((0.035, 0, 0), (1.5708, 0, 1.5708), (0, 0, 1), 0.007, (0, 0, -0.00351)),
    ((0, 0, 0), (0, 0, 0), (0, 0, 0), 0.52, (-0.00006, -0.00003, 0.0321436689908876)),
    ((0, 0, 0.13503), (1.5708, 0, 1.5708), (0, 0, -1), 0.0264822021416248,
     (0.000277816920932317, -0.0467673824063769, -0.00921030054508036)),
    ((0, 0, 0.13503), (-1.5708, 0, 1.5708), (0, 0, 1), 0.0264822021416248,
     (0.000277816920932317, 0.0467673824063769, -0.00921030054508036)),
)


def _rpy(r, p, y):
    cr, sr, cp, sp, cy, sy = np.cos(r), np.sin(r), np.cos(p), np.sin(p), np.cos(y), np.sin(y)
    return np.array([
        [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
        [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
        [-sp, cp * sr, cp * cr],
    ])


def _axis_angle(axis, a):
    x, y, z = axis
    c, s = np.cos(a), np.sin(a)
    C = 1 - c
    return np.array([
        [c + x * x * C, x * y * C - z * s, x * z * C + y * s],
        [y * x * C + z * s, c + y * y * C, y * z * C - x * s],
        [z * x * C - y * s, z * y * C + x * s, c + z * z * C],
    ])


_ORIGINS = tuple((_rpy(*b[1]), np.array(b[0], float)) for b in _BODIES)
_AXES = tuple(np.array(b[2], float) for b in _BODIES)
_MASSES = np.array([b[3] for b in _BODIES])
_COMS = tuple(np.array(b[4], float) for b in _BODIES)


def forward(q):
    """Joint pivots and world axes for J1..J6, plus each link frame (R, p)."""
    R, p = np.eye(3), np.zeros(3)
    pivots, axes, frames = [], [], []
    for i in range(6):
        Ro, po = _ORIGINS[i]
        p = p + R @ po
        R = R @ Ro
        pivots.append(p.copy())
        axes.append(R @ _AXES[i])
        R = R @ _axis_angle(_AXES[i], q[i])
        frames.append((R.copy(), p.copy()))
    return pivots, axes, frames


def _torque_z(axis, pivot, point):
    """Gravity torque about `axis` per unit mass*g at `point` (world Z up)."""
    r = point - pivot
    return axis[0] * r[1] - axis[1] * r[0]


def arm_gravity(q, opening_m=0.0):
    """Holding torque (N m) of arm + official gripper; opening is total jaw width."""
    q = np.asarray(q, float)
    pivots, axes, frames = forward(q)
    R6, p6 = frames[5]
    Rg, pg = R6 @ _ORIGINS[6][0], p6 + R6 @ _ORIGINS[6][1]
    points = [(i, frames[i][0] @ _COMS[i] + frames[i][1]) for i in range(6)]
    points.append((5, Rg @ _COMS[6] + pg))
    for k, s in ((7, 0.5), (8, -0.5)):
        Rk = Rg @ _ORIGINS[k][0]
        pk = pg + Rg @ _ORIGINS[k][1] + Rk @ (_AXES[k] * s * opening_m)
        points.append((5, Rk @ _COMS[k] + pk))
    tau = np.zeros(6)
    for (last, c), m in zip(points, _MASSES):
        for i in range(last + 1):
            tau[i] += m * G * _torque_z(axes[i], pivots[i], c)
    return tau


def payload_regressor(q):
    """Y (6x4) with tau = Y @ [m, m*cx, m*cy, m*cz]; com in link6 frame."""
    pivots, axes, frames = forward(np.asarray(q, float))
    R6, p6 = frames[5]
    Y = np.zeros((6, 4))
    for i in range(6):
        a, r = axes[i], p6 - pivots[i]
        Y[i, 0] = a[0] * r[1] - a[1] * r[0]
        Y[i, 1:] = a[0] * R6[1] - a[1] * R6[0]
    return G * Y


TCP_SOURCES = ("flange", "urdf", "measured")
DEFAULT_GRIPPER_MAX_M = 0.1


@dataclass
class Tcp:
    """Tool center point relative to the flange (link6) frame.

    source "flange" means no offset is known: the TCP is the flange itself.
    """

    xyz: np.ndarray = field(default_factory=lambda: np.zeros(3))
    rpy_deg: np.ndarray = field(default_factory=lambda: np.zeros(3))
    gripper_max_m: float = DEFAULT_GRIPPER_MAX_M
    source: str = "flange"

    def __post_init__(self):
        self.xyz = np.asarray(self.xyz, float).reshape(3)
        self.rpy_deg = np.asarray(self.rpy_deg, float).reshape(3)
        if self.source not in TCP_SOURCES:
            raise ValueError(f"tcp.source must be one of {TCP_SOURCES}, got {self.source!r}")

    @property
    def frame(self):
        """(R, p) of the TCP in the flange frame."""
        return _rpy(*np.radians(self.rpy_deg)), self.xyz.copy()

    @property
    def label(self):
        return "flange" if self.source == "flange" else f"tcp({self.source})"

    @classmethod
    def from_dict(cls, d):
        if not d:
            return cls()
        return cls(xyz=d.get("xyz", [0, 0, 0]), rpy_deg=d.get("rpy_deg", [0, 0, 0]),
                   gripper_max_m=float(d.get("gripper_max_m", DEFAULT_GRIPPER_MAX_M)),
                   source=d.get("source", "flange"))

    def to_dict(self):
        return {
            "xyz": [round(float(x), 5) for x in self.xyz],
            "rpy_deg": [round(float(x), 3) for x in self.rpy_deg],
            "gripper_max_m": round(float(self.gripper_max_m), 4),
            "source": self.source,
        }


@dataclass
class Tool:
    """Identified end-of-arm configuration. Payload is relative to the official gripper."""

    name: str = "gripper"
    payload: np.ndarray = field(default_factory=lambda: np.zeros(4))
    scale: np.ndarray = field(default_factory=lambda: np.ones(6))
    feedback_sign: np.ndarray = field(default_factory=lambda: np.ones(6))
    info: dict = field(default_factory=dict)
    tcp: Tcp = field(default_factory=Tcp)

    def gravity(self, q, opening_m=0.0):
        return self.scale * arm_gravity(q, opening_m) + payload_regressor(q) @ self.payload

    @property
    def mass_kg(self):
        return float(self.payload[0])

    @property
    def com_m(self):
        m = self.payload[0]
        return (self.payload[1:] / m).tolist() if abs(m) > 1e-4 else [0.0, 0.0, 0.0]

    @classmethod
    def load(cls, name_or_path):
        path = Path(name_or_path)
        if not path.suffix:
            path = TOOLS_DIR / f"{name_or_path}.json"
        d = json.loads(path.read_text())
        if "payload_theta" in d:
            theta = np.asarray(d["payload_theta"], float)
        else:
            m = float(d.get("payload_mass_kg", 0.0))
            theta = np.concatenate([[m], m * np.asarray(d.get("payload_com_m", [0, 0, 0]), float)])
        return cls(
            name=d.get("name", path.stem),
            payload=theta,
            scale=np.asarray(d.get("scale", [1.0] * 6), float),
            feedback_sign=np.asarray(d.get("feedback_sign", [1.0] * 6), float),
            info=d.get("info", {}),
            tcp=Tcp.from_dict(d.get("tcp")),
        )

    def save(self, path=None):
        path = Path(path) if path else TOOLS_DIR / f"{self.name}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        d = {
            "name": self.name,
            "payload_theta": [round(float(x), 6) for x in self.payload],
            "payload_mass_kg": round(self.mass_kg, 5),
            "payload_com_m": [round(x, 5) for x in self.com_m],
            "scale": [round(float(x), 4) for x in self.scale],
            "feedback_sign": [int(x) for x in self.feedback_sign],
            "tcp": self.tcp.to_dict(),
            "info": self.info,
        }
        path.write_text(json.dumps(d, indent=2, ensure_ascii=False) + "\n")
        return path
