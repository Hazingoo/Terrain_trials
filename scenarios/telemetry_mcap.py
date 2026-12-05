"""Terrain-trials telemetry (``telemetry.json``, schema v1 or v2) -> MCAP.

One message per 50 Hz sample on each time-series topic, JSON-encoded with a JSON Schema, which is
an encoding Alloy decodes into named fields (docs.usealloy.ai, integrations/log-formats). Timestamps
are the run's wall-clock start plus simulation time, in nanoseconds, so recordings sort by date.

Topics
    /go2/base_state       position, linear/angular velocity, roll/pitch/yaw, tilt, clearance
    /go2/command          scheduled command and the command actually sent to the policy
    /go2/controller       heading/lateral errors and speed scale of the command shaper
    /go2/joint_states     12 joint names, positions, velocities, efforts            (v2)
    /go2/foot_contacts    per-foot contact force and in-contact flags, if measured  (v2)
    /go2/leg_load         per-leg calf incoming joint force, a foot-load proxy      (v2)
    /environment/surface  feature, part and friction under the robot, terrain height
    /environment/spec     the environment spec and controller (once, at the start)
    /events               fall / goal_reached events
    /run/result           checks and results (once, at the end)

Runs remotely in the Antioch scenario and locally as a fallback; needs only the ``mcap`` package.
"""

from __future__ import annotations

import json

SCHEMA_ENCODING = "jsonschema"
MESSAGE_ENCODING = "json"
_NUM = {"type": "number"}

TOPICS = {
    "/go2/base_state": ("terrain_trials.BaseState", {
        "type": "object", "properties": {k: _NUM for k in (
            "t", "x", "y", "z", "vx", "vy", "vz", "speed", "wx", "wy", "wz", "roll_deg", "pitch_deg", "yaw_deg",
            "tilt_deg", "clearance", "terrain_z")} | {"phase": {"type": "string"}}}),
    "/go2/command": ("terrain_trials.Command", {
        "type": "object", "properties": {k: _NUM for k in (
            "t", "scheduled_vx", "scheduled_vy", "scheduled_wz", "vx", "vy", "wz")}}),
    "/go2/controller": ("terrain_trials.ControllerState", {
        "type": "object", "properties": {k: _NUM for k in ("t", "heading_err_rad", "lateral_err_m", "speed_scale")}}),
    "/go2/joint_states": ("terrain_trials.JointStates", {
        "type": "object", "properties": {
            "t": _NUM, "name": {"type": "array", "items": {"type": "string"}},
            "position": {"type": "array", "items": _NUM}, "velocity": {"type": "array", "items": _NUM},
            "effort": {"type": "array", "items": _NUM}}}),
    "/go2/foot_contacts": ("terrain_trials.FootContacts", {
        "type": "object", "properties": {
            "t": _NUM, "name": {"type": "array", "items": {"type": "string"}},
            "force_n": {"type": "array", "items": _NUM}, "in_contact": {"type": "array", "items": {"type": "boolean"}}}}),
    "/go2/leg_load": ("terrain_trials.LegLoad", {
        "type": "object", "properties": {"t": _NUM, "name": {"type": "array", "items": {"type": "string"}},
                                         "force_n": {"type": "array", "items": _NUM}}}),
    "/environment/surface": ("terrain_trials.Surface", {
        "type": "object", "properties": {
            "t": _NUM, "feature": {"type": ["integer", "null"]}, "kind": {"type": "string"}, "part": {"type": "string"},
            "friction": _NUM, "terrain_z": _NUM}}),
    "/environment/spec": ("terrain_trials.EnvironmentSpec", {"type": "object"}),
    "/events": ("terrain_trials.Event", {
        "type": "object", "properties": {"type": {"type": "string"}, "t": _NUM, "x": _NUM, "y": _NUM, "reason": {"type": "string"}}}),
    "/run/result": ("terrain_trials.RunResult", {"type": "object"}),
}


def _col(cols: dict, key: str, i: int, default=0.0):
    v = cols.get(key)
    return v[i] if v is not None and i < len(v) else default


def write_mcap(payload: dict, path: str, *, start_unix_ns: int | None = None, checks: list | None = None) -> dict:
    """Write ``payload`` (the telemetry.json dict) to ``path``. Returns {topic: message_count}."""
    from mcap.writer import CompressionType, Writer

    cols = payload["columns"]
    n = len(cols["t"])
    t0_ns = int(start_unix_ns if start_unix_ns is not None else payload.get("start_unix_ns") or 0)
    stamp = lambda t: t0_ns + int(round(float(t) * 1e9))  # noqa: E731
    joints, contacts, leg_load = payload.get("joints"), payload.get("contacts"), payload.get("leg_load")
    counts: dict[str, int] = {}

    with open(path, "wb") as fh:
        w = Writer(fh, compression=CompressionType.NONE)
        w.start(profile="", library="terrain-trials telemetry_mcap")
        ch = {}
        for topic, (name, schema) in TOPICS.items():
            if topic == "/go2/joint_states" and not joints:
                continue
            if topic == "/go2/foot_contacts" and not contacts:
                continue
            if topic == "/go2/leg_load" and not leg_load:
                continue
            sid = w.register_schema(name=name, encoding=SCHEMA_ENCODING, data=json.dumps(schema).encode())
            ch[topic] = w.register_channel(topic=topic, message_encoding=MESSAGE_ENCODING, schema_id=sid)
            counts[topic] = 0

        def emit(topic, t, msg):
            ns = stamp(t)
            w.add_message(ch[topic], log_time=ns, publish_time=ns, sequence=counts[topic], data=json.dumps(msg, separators=(",", ":")).encode())
            counts[topic] += 1

        meta = {"spec_hash": str((payload.get("derived") or {}).get("spec_hash", "")),
                "spec_name": str((payload.get("spec") or {}).get("name", "")),
                "rate_hz": str(payload.get("rate_hz", "")), "telemetry_schema": str(payload.get("schema", ""))}
        w.add_metadata("terrain_trials", meta)
        emit("/environment/spec", cols["t"][0] if n else 0.0,
             {"spec": payload.get("spec"), "derived": payload.get("derived"), "controller": payload.get("controller")})

        for i in range(n):
            t = cols["t"][i]
            emit("/go2/base_state", t, {k: _col(cols, k, i) for k in (
                "t", "x", "y", "z", "vx", "vy", "vz", "speed", "wx", "wy", "wz", "roll_deg", "pitch_deg", "yaw_deg",
                "tilt_deg", "clearance", "terrain_z")} | {"phase": _col(cols, "phase", i, "")})
            emit("/go2/command", t, {"t": t, "vx": _col(cols, "cmd_vx", i), "vy": _col(cols, "cmd_vy", i), "wz": _col(cols, "cmd_wz", i),
                                     "scheduled_vx": _col(cols, "sched_vx", i, _col(cols, "cmd_vx", i)),
                                     "scheduled_vy": _col(cols, "sched_vy", i, _col(cols, "cmd_vy", i)),
                                     "scheduled_wz": _col(cols, "sched_wz", i, _col(cols, "cmd_wz", i))})
            emit("/go2/controller", t, {"t": t, "heading_err_rad": _col(cols, "heading_err", i), "lateral_err_m": _col(cols, "lateral_err", i),
                                        "speed_scale": _col(cols, "speed_scale", i, 1.0)})
            feat = _col(cols, "surface_feature", i, None)
            emit("/environment/surface", t, {"t": t, "feature": None if feat is None else int(feat), "kind": _col(cols, "surface_kind", i, ""),
                                             "part": _col(cols, "surface_part", i, ""), "friction": _col(cols, "surface_friction", i),
                                             "terrain_z": _col(cols, "terrain_z", i)})
            if joints and i < len(joints["position"]):
                eff = joints.get("effort")
                emit("/go2/joint_states", t, {"t": t, "name": joints["names"], "position": joints["position"][i],
                                              "velocity": joints["velocity"][i], "effort": eff[i] if eff and i < len(eff) else []})
            if leg_load and i < len(leg_load["force_n"]):
                emit("/go2/leg_load", t, {"t": t, "name": leg_load["names"], "force_n": leg_load["force_n"][i]})
            if contacts and i < len(contacts["force"]):
                emit("/go2/foot_contacts", t, {"t": t, "name": contacts["names"], "force_n": contacts["force"][i],
                                               "in_contact": contacts["in_contact"][i]})

        for ev in payload.get("events") or []:
            emit("/events", ev.get("t", 0.0), ev)
        end_t = cols["t"][-1] if n else 0.0
        emit("/run/result", end_t, {"results": payload.get("results"), "checks": checks if checks is not None else payload.get("checks")})
        w.finish()
    return counts


def read_summary(path: str) -> dict:
    """Topic -> message count and time range, read back with the mcap reader (used by the tests)."""
    from mcap.reader import make_reader

    out: dict[str, dict] = {}
    with open(path, "rb") as fh:
        reader = make_reader(fh)
        for schema, channel, message in reader.iter_messages():
            d = out.setdefault(channel.topic, {"count": 0, "schema": schema.name, "start_ns": message.log_time, "end_ns": message.log_time})
            d["count"] += 1
            d["end_ns"] = max(d["end_ns"], message.log_time)
    return out


# ── SO-101 arm (terrain-trials.arm-telemetry/v1) ────────────────────────────

ARM_TOPICS = {
    "/so101/joint_states": ("terrain_trials.ArmJointStates", {
        "type": "object", "properties": {
            "t": _NUM, "name": {"type": "array", "items": {"type": "string"}},
            "position": {"type": "array", "items": _NUM}, "target": {"type": "array", "items": _NUM},
            "velocity": {"type": "array", "items": _NUM}, "effort": {"type": "array", "items": _NUM}}}),
    "/so101/grasp_site": ("terrain_trials.GraspSite", {
        "type": "object", "properties": {k: _NUM for k in (
            "t", "cmd_x", "cmd_y", "cmd_z", "x", "y", "z", "tracking_err_m", "fk_err_m")}}),
    "/so101/gripper": ("terrain_trials.Gripper", {
        "type": "object", "properties": {k: _NUM for k in ("t", "angle_deg", "cmd_deg", "effort")}}),
    "/object/cube": ("terrain_trials.Cube", {
        "type": "object", "properties": {k: _NUM for k in (
            "t", "x", "y", "z", "tilt_deg", "yaw_deg", "speed", "height_above_support_m", "dist_to_grasp_site_m",
            "dist_to_target_xy_m")} | {"held": {"type": "boolean"}}}),
    "/task/phase": ("terrain_trials.TaskPhase", {"type": "object", "properties": {"t": _NUM, "phase": {"type": "string"}}}),
    "/environment/spec": ("terrain_trials.ArmTaskSpec", {"type": "object"}),
    "/events": ("terrain_trials.Event", {"type": "object", "properties": {"type": {"type": "string"}, "t": _NUM, "phase": {"type": "string"}}}),
    "/run/result": ("terrain_trials.RunResult", {"type": "object"}),
}


def write_arm_mcap(payload: dict, path: str, *, start_unix_ns: int | None = None) -> dict:
    """Write an arm telemetry.json dict to MCAP. Returns {topic: message_count}."""
    from mcap.writer import CompressionType, Writer

    cols = payload["columns"]
    n = len(cols["t"])
    t0_ns = int(start_unix_ns if start_unix_ns is not None else payload.get("start_unix_ns") or 0)
    stamp = lambda t: t0_ns + int(round(float(t) * 1e9))  # noqa: E731
    joints = payload.get("joints") or {}
    counts: dict[str, int] = {}
    with open(path, "wb") as fh:
        w = Writer(fh, compression=CompressionType.NONE)
        w.start(profile="", library="terrain-trials telemetry_mcap")
        ch = {}
        for topic, (name, schema) in ARM_TOPICS.items():
            sid = w.register_schema(name=name, encoding=SCHEMA_ENCODING, data=json.dumps(schema).encode())
            ch[topic] = w.register_channel(topic=topic, message_encoding=MESSAGE_ENCODING, schema_id=sid)
            counts[topic] = 0

        def emit(topic, t, msg):
            ns = stamp(t)
            w.add_message(ch[topic], log_time=ns, publish_time=ns, sequence=counts[topic], data=json.dumps(msg, separators=(",", ":")).encode())
            counts[topic] += 1

        w.add_metadata("terrain_trials", {"robot": "so101", "spec_hash": str((payload.get("derived") or {}).get("spec_hash", "")),
                                          "spec_name": str((payload.get("spec") or {}).get("name", "")),
                                          "rate_hz": str(payload.get("rate_hz", "")), "telemetry_schema": str(payload.get("schema", ""))})
        emit("/environment/spec", cols["t"][0] if n else 0.0,
             {"spec": payload.get("spec"), "derived": payload.get("derived"), "controller": payload.get("controller"), "frames": payload.get("frames")})
        last_phase = None
        for i in range(n):
            t = cols["t"][i]
            g = lambda k, d=0.0: _col(cols, k, i, d)  # noqa: E731
            if joints.get("position") and i < len(joints["position"]):
                eff = joints.get("effort") or []
                emit("/so101/joint_states", t, {"t": t, "name": joints["names"], "position": joints["position"][i],
                                                "target": (joints.get("target") or [[]] * n)[i], "velocity": joints["velocity"][i],
                                                "effort": (eff[i] if i < len(eff) and eff[i] is not None else [])})
            emit("/so101/grasp_site", t, {"t": t, "cmd_x": g("site_cmd_x"), "cmd_y": g("site_cmd_y"), "cmd_z": g("site_cmd_z"),
                                          "x": g("site_x"), "y": g("site_y"), "z": g("site_z"), "tracking_err_m": g("site_err"), "fk_err_m": g("fk_err")})
            emit("/so101/gripper", t, {"t": t, "angle_deg": g("gripper_deg"), "cmd_deg": g("gripper_cmd_deg"), "effort": g("gripper_effort")})
            emit("/object/cube", t, {"t": t, "x": g("cube_x"), "y": g("cube_y"), "z": g("cube_z"), "tilt_deg": g("cube_tilt_deg"),
                                     "yaw_deg": g("cube_yaw_deg"), "speed": g("cube_speed"), "height_above_support_m": g("cube_height"),
                                     "dist_to_grasp_site_m": g("cube_site_dist"), "dist_to_target_xy_m": g("target_dist_xy"), "held": bool(g("held", 0))})
            ph = g("phase", "")
            if ph != last_phase:
                emit("/task/phase", t, {"t": t, "phase": ph})
                last_phase = ph
        for ev in payload.get("events") or []:
            emit("/events", ev.get("t", 0.0), ev)
        emit("/run/result", cols["t"][-1] if n else 0.0, {"results": payload.get("results"), "checks": payload.get("checks")})
        w.finish()
    return counts
