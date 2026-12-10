"""Left/right arm presets for a dual PiperX station.

Ports match ENPIRE's LEFT/RIGHT_FOLLOWER_PORT and ASPIRE's station profiles.
CAN names come from can_muti_activate.sh, which binds each USB-CAN adapter's
bus-info to a fixed name so a re-plug cannot swap the arms.
Explicit --channel / --port / --tool always win over the preset.
"""

from .gravity import TOOLS_DIR

SIDES = {
    "left": {"channel": "can_left", "port": 11333},
    "right": {"channel": "can_right", "port": 11334},
}
SINGLE = {"channel": "can0", "port": 11333, "tool": "gripper"}
SIDE_TOOL_BASE = "gripper_d405"


def add_side_args(ap, *, channel=True, port=False, tool=True):
    ap.add_argument("--side", choices=sorted(SIDES), help="dual-arm preset: CAN name, port, tool file")
    if channel:
        ap.add_argument("--channel", help="CAN interface (default can0, or can_left/can_right with --side)")
    if port:
        ap.add_argument("--port", type=int, help="portal port (default 11333, or 11333/11334 with --side)")
    if tool:
        ap.add_argument("--tool", help="tool json name in piperx_mit/tools or a path "
                        f"(default gripper, or {SIDE_TOOL_BASE}_<side> with --side)")


def side_tool(side):
    return f"{SIDE_TOOL_BASE}_{side}"


def resolve_side(args, *, tool_required=False):
    """Fill channel/port/tool from --side. Returns args for chaining."""
    side = getattr(args, "side", None)
    preset = dict(SINGLE, **(dict(SIDES[side], tool=side_tool(side)) if side else {}))
    for key in ("channel", "port", "tool"):
        if hasattr(args, key) and getattr(args, key) is None:
            if key == "tool" and tool_required and not side:
                raise SystemExit("--tool is required (or pass --side left|right)")
            setattr(args, key, preset[key])
    return args


def check_tool_exists(args):
    """Fail early when a side's tool file has not been identified yet."""
    tool = getattr(args, "tool", None)
    if not tool or "/" in tool or tool.endswith(".json"):
        return
    if not (TOOLS_DIR / f"{tool}.json").exists():
        hint = f" Run: python -m piperx_mit.gravity_id --side {args.side}" if getattr(args, "side", None) else ""
        raise SystemExit(f"tool file {TOOLS_DIR / (tool + '.json')} not found.{hint}")
