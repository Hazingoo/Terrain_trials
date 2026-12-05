"""Deterministic failure analysis of one run, computed only from its recorded telemetry and spec.

This is Terrain Trials' own first-pass explanation, shown next to (never instead of) the Alloy
investigation. Every claim carries the telemetry signal and time window it was derived from, so it
can be checked against the plots and against Alloy's reading of the same MCAP.

Works on telemetry schema v1 (base state + command) and v2 (adds joints, contacts, angular velocity,
scheduled vs applied command, surface under the robot).
"""

from __future__ import annotations

import math
import statistics

from app.paths import ts

ANALYSIS_SCHEMA = "terrain-trials.analysis/v1"
BODY_HALF_WIDTH = 0.15  # m, Go2 trunk half-width; the feet sit at about +/-0.15 m


def _walk_indices(c: dict) -> list[int]:
    return [i for i, p in enumerate(c["phase"]) if p == "walk"]


def _surfaces(c: dict, spec) -> list[dict]:
    """Per-sample surface under the robot: from v2 columns, else recomputed from the spec."""
    if "surface_kind" in c:
        fi = lambda v: None if v is None else int(v)  # noqa: E731  (older v2 files stored the index as a float)
        return [{"feature": fi(c["surface_feature"][i]), "kind": c["surface_kind"][i], "part": c["surface_part"][i],
                 "friction": c["surface_friction"][i]} for i in range(len(c["t"]))]
    return [ts.surface_at(spec, c["x"][i], c["y"][i]) for i in range(len(c["t"]))]


def _sched(c: dict, key: str) -> list[float]:
    return c.get(f"sched_{key}") or c[f"cmd_{key}"]


def _lateral(c: dict, i0: int) -> list[float]:
    """Offset to the left of the intended line. v2 records it; v1 falls back to y minus the settled y."""
    lat = c.get("lateral_err")
    if lat and any(abs(v) > 1e-9 for v in lat):
        return lat
    return [y - c["y"][i0] for y in c["y"]]


def _feature_label(spec, idx) -> str:
    if idx is None:
        return "flat ground"
    f = spec.features[idx]
    if f.kind == "ramp":
        return f"the {f.angle_deg:g}° ramp (feature {idx + 1})"
    if f.kind == "stairs":
        return f"the stairs (feature {idx + 1}, {f.step_height_m * 100:.0f} cm steps)"
    if f.kind == "rough":
        return f"the rough strip (feature {idx + 1}, blocks up to {f.max_height_m * 100:.0f} cm)"
    if f.kind == "friction_patch":
        return f"the {f.label} patch (feature {idx + 1}, μ {f.friction:g})"
    return f"the {'loose ' if getattr(f, 'dynamic', False) else ''}box (feature {idx + 1})"


def metrics(record: dict, tel: dict | None) -> dict:
    """Comparable performance metrics for one run (used by the comparison table)."""
    r = record.get("results") or {}
    out = {
        "verdict": record.get("verdict"), "fell": r.get("fell"), "fall_walk_t_s": (r.get("fall") or {}).get("walk_t"),
        "reached_goal": r.get("reached_goal"), "goal_time_s": r.get("goal_time_s"), "progress_x_m": r.get("progress_x_m"),
        "max_x_m": r.get("max_x_m"), "goal_x_m": r.get("goal_x_m"), "path_m": r.get("path_m"),
        "mean_speed_mps": r.get("mean_speed_mps"), "max_tilt_deg": r.get("max_tilt_deg"), "min_clearance_m": r.get("min_clearance_m"),
    }
    goal = r.get("goal_x_m")
    out["course_completion"] = round(min(1.0, max(0.0, (r.get("max_x_m") or 0.0) / goal)), 3) if goal else None
    if tel:
        c = tel["columns"]
        w = _walk_indices(c)
        if w:
            i0 = w[0]
            lat = _lateral(c, i0)
            out["max_lateral_offset_m"] = round(max(abs(lat[i]) for i in w), 3)
            yaw0 = c["yaw_deg"][i0]
            straight = [i for i in w if abs(_sched(c, "wz")[i]) < 1e-6]
            out["max_heading_drift_deg"] = round(max((abs((c["yaw_deg"][i] - yaw0 + 180) % 360 - 180) for i in straight), default=0.0), 1)
            moving = [i for i in w if _sched(c, "vx")[i] > 0.2]
            if moving:
                out["speed_tracking"] = round(statistics.fmean(c["vx"][i] for i in moving) / statistics.fmean(_sched(c, "vx")[i] for i in moving), 3)
    return out


def compare(a: dict, b: dict) -> list[dict]:
    """Rows of (metric, original, improved, delta, better?) for two metrics dicts."""
    spec = [  # key, label, higher_is_better (None = informational)
        ("fell", "fell", False), ("fall_walk_t_s", "time to fall (s)", True), ("reached_goal", "reached goal", True),
        ("goal_time_s", "time to goal (s)", False), ("course_completion", "course completion", True),
        ("max_x_m", "furthest x (m)", True), ("progress_x_m", "progress x (m)", True), ("path_m", "path length (m)", None),
        ("mean_speed_mps", "mean speed (m/s)", True), ("speed_tracking", "speed tracking (vx / cmd)", True),
        ("max_lateral_offset_m", "max lateral offset (m)", False), ("max_heading_drift_deg", "max heading drift (°)", False),
        ("max_tilt_deg", "max tilt (°)", False), ("min_clearance_m", "min clearance (m)", True),
    ]
    rows = []
    for key, label, hib in spec:
        va, vb = a.get(key), b.get(key)
        delta, better = None, None
        if isinstance(va, bool) or isinstance(vb, bool):
            if va is not None and vb is not None and va != vb and hib is not None:
                better = (vb is True) == hib
        elif isinstance(va, (int, float)) and isinstance(vb, (int, float)):
            delta = round(vb - va, 3)
            if hib is not None and abs(delta) > 1e-9:
                better = (delta > 0) == hib
        rows.append({"metric": key, "label": label, "original": va, "improved": vb, "delta": delta, "better": better})
    return rows


def analyse(record: dict, tel: dict) -> dict:
    spec = ts.parse(record["spec"])
    c = tel["columns"]
    r = record.get("results") or {}
    fall = r.get("fall")
    settle_s = float(tel.get("settle_s", 1.5))
    w = _walk_indices(c)
    out = {"schema": ANALYSIS_SCHEMA, "source": "Terrain Trials telemetry analysis (computed locally from the recorded telemetry; not Alloy)",
           "telemetry_schema": tel.get("schema"), "run_id": record["run_id"], "failed": record.get("verdict") != "passed",
           "metrics": metrics(record, tel), "evidence": [], "causes": [], "recommendations": [], "experiments": [], "timeline": []}
    if not w:
        out["headline"] = "No walking telemetry recorded."
        return out
    i0 = w[0]
    surf = _surfaces(c, spec)
    lat = _lateral(c, i0)
    svx = _sched(c, "vx")
    t = c["t"]
    fall_i = None
    if fall:
        fall_i = min(range(len(t)), key=lambda i: abs(t[i] - fall["t"]))
    pre = [i for i in w if fall_i is None or i < fall_i]  # walking samples before the fall began
    if not pre:
        pre = w
    ev = out["evidence"]

    def evidence(signal, observation, t0, t1, **vals):
        eid = f"e{len(ev) + 1}"
        ev.append({"id": eid, "signal": signal, "observation": observation, "t_from": round(t0, 2), "t_to": round(t1, 2),
                   "walk_t_from": round(t0 - settle_s, 2), "walk_t_to": round(t1 - settle_s, 2), **vals})
        return eid

    # the last course feature the robot stood on before the fall (it may have just left it)
    last_feature = None
    if fall:
        recent = [i for i in pre if surf[i]["feature"] is not None and t[i] >= fall["t"] - 1.5]
        last_feature = surf[recent[-1]]["feature"] if recent else None
    engine = ((r.get("physics") or {}).get("engine"))

    # ── when ────────────────────────────────────────────────────────────────
    if fall:
        s_fall = surf[fall_i]
        on = _feature_label(spec, s_fall["feature"])
        if s_fall["feature"] is None and last_feature is not None:
            on = "the side of " + _feature_label(spec, last_feature)
        out["failure"] = {"t_s": fall["t"], "walk_t_s": fall["walk_t"], "x_m": fall["x"], "y_m": fall["y"], "reason": fall["reason"],
                          "tilt_deg": fall["tilt_deg"], "clearance_m": fall["clearance_m"], "surface": s_fall,
                          "last_feature": last_feature, "on": on}
        out["timeline"].append({"walk_t": fall["walk_t"], "text": f"fall detected ({fall['reason']}) at x={fall['x']:.2f} m, y={fall['y']:.2f} m"})
    elif out["failed"]:
        out["failure"] = {"t_s": None, "walk_t_s": None, "reason": "did not meet the success criteria",
                          "detail": [ch["detail"] for ch in record.get("checks", []) if not ch.get("passed")]}

    # ── per-surface speed tracking (where did progress stall?) ──────────────
    segs: dict = {}
    for i in pre:
        key = (surf[i]["feature"], surf[i]["part"])
        segs.setdefault(key, []).append(i)
    stall = None
    for (fi, part), idx in segs.items():
        moving = [i for i in idx if svx[i] > 0.2]
        if len(moving) < 15:  # under 0.3 s on this surface
            continue
        ratio = statistics.fmean(c["vx"][i] for i in moving) / statistics.fmean(svx[i] for i in moving)
        if ratio < 0.35 and (stall is None or ratio < stall[2]):
            stall = (fi, part, ratio, moving)
    if stall:
        fi, part, ratio, moving = stall
        eid = evidence("vx vs scheduled cmd_vx", f"forward speed was {ratio * 100:.0f}% of the command on {_feature_label(spec, fi)} ({part})",
                       t[moving[0]], t[moving[-1]], ratio=round(ratio, 3))
        f = spec.features[fi] if fi is not None else None
        detail = f"While on {_feature_label(spec, fi)} ({part}) the robot made only {ratio * 100:.0f}% of the commanded forward speed."
        ev_ids = [eid]
        if f is not None and f.kind == "ramp" and part == "incline":
            mu = surf[moving[0]]["friction"]
            tan = math.tan(math.radians(f.angle_deg))
            eid2 = evidence("surface friction vs slope", f"μ {mu:g} against tan({f.angle_deg:g}°) = {tan:.2f}: friction margin {mu / tan:.2f}×",
                            t[moving[0]], t[moving[-1]], friction=mu, tan_slope=round(tan, 3))
            ev_ids.append(eid2)
            detail += (f" The incline needs a friction coefficient above tan({f.angle_deg:g}°) = {tan:.2f} just to stand without sliding;"
                       f" this surface has μ {mu:g}, a margin of only {mu / tan:.2f}× for a dynamic trot.")
            if engine != "physx":
                detail += (" Caveat: this run used the " + (engine or "Newton") + " engine, which ignored authored surface friction"
                           " in earlier checks (see terrain_trial_physx), so the stall may come from the slope alone.")
        out["causes"].append({"id": "stall", "title": "Forward progress stalled", "detail": detail,
                              "confidence": "strong" if ratio < 0.2 else "moderate", "evidence": ev_ids})
        out["timeline"].append({"walk_t": round(t[moving[0]] - settle_s, 2), "text": f"progress stalls on {_feature_label(spec, fi)} ({part})"})

    # ── backwards sliding while commanded forward ───────────────────────────
    back = [i for i in pre if svx[i] > 0.2 and c["vx"][i] < -0.05]
    if len(back) >= 15:
        eid = evidence("vx", f"moved backwards for {len(back) * 0.02:.1f} s while commanded forward (min vx {min(c['vx'][i] for i in back):.2f} m/s)",
                       t[back[0]], t[back[-1]])
        out["causes"].append({"id": "slip_back", "title": "Sliding backwards", "detail": "The base moved backwards while the command was forward: the feet were slipping.",
                              "confidence": "moderate", "evidence": [eid]})

    # ── lateral drift and walking off a feature's side edge ─────────────────
    max_lat_i = max(pre, key=lambda i: abs(lat[i]))
    max_lat = lat[max_lat_i]
    drift_cause = None
    if abs(max_lat) > 0.3:
        side = "left" if max_lat > 0 else "right"
        rate = abs(max_lat) / max(t[max_lat_i] - t[i0], 0.5)
        eid = evidence("lateral offset" + (" (lateral_err)" if c.get("lateral_err") else " (y − settled y)"),
                       f"drifted {abs(max_lat):.2f} m to the {side} ({rate:.2f} m/s average) with no sideways command",
                       t[i0], t[max_lat_i], max_offset_m=round(max_lat, 3))
        ids = [eid]
        title, detail, conf = "Lateral drift", f"The blind policy drifted {abs(max_lat):.2f} m to the {side} of its intended line.", "moderate"
        if fall:
            # the last feature (ramp/stairs/rough) the robot stood on before the fall
            prior = [i for i in pre if surf[i]["feature"] is not None and spec.features[surf[i]["feature"]].kind in ("ramp", "stairs", "rough")]
            if prior:
                fi = surf[prior[-1]]["feature"]
                f = spec.features[fi]
                edge = f.center_y + (f.width_m / 2 if fall["y"] > f.center_y else -f.width_m / 2)
                if abs(fall["y"] - f.center_y) > f.width_m / 2 - BODY_HALF_WIDTH:
                    ids.append(evidence("y at the fall vs feature edge", f"base at y={fall['y']:.2f} m, edge of {_feature_label(spec, fi)} at y={edge:.2f} m",
                                        t[prior[-1]], fall["t"], edge_y=round(edge, 3), feature_width_m=f.width_m))
                    title = "Walked off the side edge"
                    detail = (f"It drifted {abs(max_lat):.2f} m to the {side} until its feet crossed the side edge of {_feature_label(spec, fi)}"
                              f" (edge at y={edge:.2f} m, {f.width_m:g} m wide) and it fell off.")
                    conf = "strong"
                    out["timeline"].append({"walk_t": round(t[prior[-1]] - settle_s, 2), "text": f"last sample on {_feature_label(spec, fi)} before leaving it sideways"})
        drift_cause = {"id": "drift", "title": title, "detail": detail, "confidence": conf, "evidence": ids}
        out["causes"].append(drift_cause)

    # ── heading drift ───────────────────────────────────────────────────────
    straight = [i for i in pre if abs(_sched(c, "wz")[i]) < 1e-6]
    if straight:
        yaw0 = c["yaw_deg"][i0]
        hd = [((c["yaw_deg"][i] - yaw0 + 180) % 360 - 180, i) for i in straight]
        worst = max(hd, key=lambda p: abs(p[0]))
        if abs(worst[0]) > 10:
            eid = evidence("yaw_deg", f"heading turned {worst[0]:+.0f}° with no turn commanded", t[i0], t[worst[1]], heading_drift_deg=round(worst[0], 1))
            if drift_cause:
                drift_cause["evidence"].append(eid)
            else:
                out["causes"].append({"id": "heading", "title": "Heading drift", "detail": f"The robot turned {abs(worst[0]):.0f}° off its heading without a turn command.",
                                      "confidence": "moderate", "evidence": [eid]})

    # ── tilt build-up before the fall ───────────────────────────────────────
    if fall:
        win = [i for i in pre if t[i] >= fall["t"] - 3.0]
        if win:
            roll_peak = max(win, key=lambda i: abs(c["roll_deg"][i]))
            pitch_peak = max(win, key=lambda i: abs(c["pitch_deg"][i]))
            ev_roll = evidence("roll_deg / pitch_deg", f"in the 3 s before the fall roll peaked at {c['roll_deg'][roll_peak]:+.0f}° and pitch at {c['pitch_deg'][pitch_peak]:+.0f}°",
                               t[win[0]], fall["t"])
            dominant = "roll (sideways)" if abs(c["roll_deg"][roll_peak]) > abs(c["pitch_deg"][pitch_peak]) else "pitch (fore-aft)"
            out["causes"].append({"id": "tilt", "title": f"Tipped over in {dominant}", "detail":
                                  f"The fall was triggered by {fall['reason']}; the dominant rotation before it was {dominant}.",
                                  "confidence": "strong", "evidence": [ev_roll]})
            onset = next((i for i in win if c["tilt_deg"][i] > 0.5 * spec.success.max_tilt_deg), None)
            if onset is not None:
                out["timeline"].append({"walk_t": round(t[onset] - settle_s, 2), "text": f"tilt passes {0.5 * spec.success.max_tilt_deg:.0f}°"})

    # ── contacts and joints (telemetry v2) ──────────────────────────────────
    contacts = tel.get("contacts")
    if fall and contacts and contacts.get("force"):
        win = [i for i in w if fall["t"] - 1.0 <= t[i] < fall["t"]]
        base = [i for i in w if t[i] < fall["t"] - 1.0]
        if win and base:
            for k, name in enumerate(contacts["names"]):
                frac_win = statistics.fmean(1.0 if contacts["in_contact"][i][k] else 0.0 for i in win)
                frac_base = statistics.fmean(1.0 if contacts["in_contact"][i][k] else 0.0 for i in base)
                if frac_base - frac_win > 0.3:
                    eid = evidence(f"foot_contacts {name}", f"{name} foot in contact {frac_win * 100:.0f}% of the last second vs {frac_base * 100:.0f}% before",
                                   t[win[0]], fall["t"])
                    out["causes"].append({"id": f"contact_{name}", "title": f"{name} foot lost ground contact", "detail":
                                          f"The {name} foot was on the ground much less in the second before the fall.", "confidence": "moderate", "evidence": [eid]})
    load = tel.get("leg_load")
    if fall and load and load.get("force_n"):
        win = [i for i in w if fall["t"] - 1.0 <= t[i] < fall["t"] and i < len(load["force_n"])]
        base = [i for i in w if t[i] < fall["t"] - 1.0 and i < len(load["force_n"])]
        if win and base:
            for k, name in enumerate(load["names"]):
                mb = statistics.fmean(load["force_n"][i][k] for i in base)
                mw = statistics.fmean(load["force_n"][i][k] for i in win)
                if mb > 1e-3 and mw < 0.5 * mb:
                    evidence(f"leg_load {name}", f"{name} leg load fell to {mw:.0f} N in the last second (walking mean {mb:.0f} N)", t[win[0]], fall["t"])
    joints = tel.get("joints")
    if fall and joints and joints.get("effort") and any(any(abs(v) > 0 for v in row) for row in joints["effort"]):
        win = [i for i in w if fall["t"] - 1.0 <= t[i] < fall["t"] and i < len(joints["effort"])]
        base = [i for i in w if t[i] < fall["t"] - 1.0 and i < len(joints["effort"])]
        if win and base:
            ratios = []
            for k, name in enumerate(joints["names"]):
                med = statistics.median(abs(joints["effort"][i][k]) for i in base) or 1e-6
                peak = max(abs(joints["effort"][i][k]) for i in win)
                ratios.append((peak / med, name, peak, med))
            ratios.sort(reverse=True)
            top = ratios[0]
            if top[0] > 2.0:
                evidence(f"joint_states effort {top[1]}", f"{top[1]} effort peaked at {top[2]:.1f} N·m in the last second ({top[0]:.1f}× its walking median {top[3]:.1f})",
                         t[win[0]], fall["t"])

    # ── obstacles near the fall ─────────────────────────────────────────────
    if fall:
        for fi, f in enumerate(spec.features):
            if f.kind == "box" and math.hypot(fall["x"] - f.x, fall["y"] - f.y) < 0.6:
                eid = evidence("position vs box", f"fell {math.hypot(fall['x'] - f.x, fall['y'] - f.y):.2f} m from {_feature_label(spec, fi)}", fall["t"], fall["t"])
                out["causes"].append({"id": f"box_{fi}", "title": "Hit an obstacle", "detail": f"The fall happened at {_feature_label(spec, fi)}.",
                                      "confidence": "moderate", "evidence": [eid]})

    # ── recommendations (command-level controller; the policy stays unchanged) ──
    ids = {cz["id"] for cz in out["causes"]}
    cfg = record.get("controller") or {}
    recs = out["recommendations"]
    if ids & {"drift", "heading"}:
        recs.append({"id": "hold_line", "title": "Hold heading and the walking line",
                     "rationale": "Closed-loop yaw and lateral correction counters the blind policy's drift, which is what took it off the feature.",
                     "controller": {"heading_kp": 1.5, "lateral_kp": 0.8, "max_vy": 0.4, "max_wz": 0.8, "label": "hold heading + line"},
                     "addresses": sorted(ids & {"drift", "heading"})})
    if ids & {"stall", "slip_back"}:
        recs.append({"id": "slow_hold", "title": "Slow down and hold the line on low grip",
                     "rationale": "A slower command lowers the peak foot shear on a low-friction incline (hypothesis to test), and line holding stops sideways sliding off the feature.",
                     "controller": {"heading_kp": 1.5, "lateral_kp": 0.8, "vx_scale": 0.6, "label": "slow + hold line"},
                     "addresses": sorted(ids & {"stall", "slip_back", "drift"})})
    if "tilt" in ids:
        typical = statistics.median(c["tilt_deg"][i] for i in pre)
        recs.append({"id": "tilt_guard", "title": "Back off speed when the body tilts",
                     "rationale": f"Normal walking tilt here was ~{typical:.0f}°; reducing speed above {typical + 6:.0f}° gives the policy more time to recover.",
                     "controller": {"heading_kp": 1.5, "lateral_kp": 0.8, "tilt_slowdown_deg": round(min(40.0, max(2.0, typical + 6)), 1),
                                    "tilt_min_scale": 0.4, "label": "tilt guard + hold line"},
                     "addresses": ["tilt"]})
    if out["failed"] and not recs:
        recs.append({"id": "hold_line", "title": "Hold heading and the walking line", "rationale": "Generic first change for a blind policy.",
                     "controller": {"heading_kp": 1.5, "lateral_kp": 0.8, "label": "hold heading + line"}, "addresses": []})
    if not out["failed"]:  # a passing run has nothing to fix; its observations stay listed as causes
        recs.clear()
    for rc in recs:  # skip what this run already used
        rc["already_applied"] = all(cfg.get(k) == v for k, v in rc["controller"].items() if k != "label")

    # ── follow-up experiments (same robot, one environment variable changed) ──
    base_spec = spec.model_dump(mode="json")
    target = (out.get("failure") or {}).get("surface", {}).get("feature")
    if target is None:
        target = last_feature
    if target is None and stall:
        target = stall[0]
    exps = out["experiments"]

    def variant(title, rationale, mutate):
        s = base_spec | {"features": [dict(f) for f in base_spec["features"]], "command": dict(base_spec["command"])}
        mutate(s)
        try:
            s = ts.parse(s).model_dump(mode="json")
        except Exception:
            return
        s["name"] = (base_spec["name"] + " · " + title)[:80]
        exps.append({"id": f"x{len(exps) + 1}", "title": title, "rationale": rationale, "spec": s})

    if target is not None:
        f = spec.features[target]
        if f.kind == "ramp":
            mu = f.friction if f.friction is not None else spec.ground.friction
            variant(f"ramp μ {min(2.0, mu + 0.4):g}", "Isolates friction: same slope with more grip.", lambda s: s["features"][target].update(friction=min(2.0, mu + 0.4)))
            variant(f"ramp {max(1.0, f.angle_deg - 4):g}°", "Isolates slope: same friction, gentler incline.", lambda s: s["features"][target].update(angle_deg=max(1.0, f.angle_deg - 4)))
            variant(f"ramp {min(6.0, f.width_m + 1.5):g} m wide", "Isolates drift: same slope and grip, more room sideways.", lambda s: s["features"][target].update(width_m=min(6.0, f.width_m + 1.5)))
        elif f.kind == "stairs":
            variant(f"steps {max(1, round((f.step_height_m - 0.03) * 100))} cm", "Finds the step height the blind policy clears.",
                    lambda s: s["features"][target].update(step_height_m=max(0.01, round(f.step_height_m - 0.03, 3))))
            variant(f"stairs {min(6.0, f.width_m + 1.5):g} m wide", "Isolates drift from step clearance.", lambda s: s["features"][target].update(width_m=min(6.0, f.width_m + 1.5)))
        elif f.kind == "rough":
            variant(f"blocks {f.max_height_m * 50:.0f} cm", "Halves the block height to find the tolerable roughness.", lambda s: s["features"][target].update(max_height_m=max(0.005, round(f.max_height_m / 2, 3))))
        elif f.kind == "friction_patch":
            variant(f"patch μ {min(2.0, f.friction * 2):g}", "Doubles the patch friction to find the slip threshold.", lambda s: s["features"][target].update(friction=min(2.0, f.friction * 2)))
    if spec.command.vx > 0.6:
        variant("vx 0.6 m/s", "Same course at a slower commanded speed (no controller).", lambda s: s["command"].update(vx=0.6))

    # ── headline ────────────────────────────────────────────────────────────
    order = {"strong": 0, "moderate": 1, "weak": 2}
    out["causes"].sort(key=lambda cz: order[cz["confidence"]])
    out["timeline"].sort(key=lambda e: e["walk_t"])
    if fall:
        # lead with the proximate cause, then what contributed to it
        prox = ["drift", "heading", "slip_back", "stall", "tilt"]
        rank = lambda cz: next((k for k, pre_id in enumerate(prox) if cz["id"] == pre_id), -1 if cz["id"].startswith(("box_", "contact_")) else 99)  # noqa: E731
        ranked = sorted(out["causes"], key=rank)
        main = ranked[0]["title"].lower() if ranked else fall["reason"]
        extra = [cz["title"].lower() for cz in ranked[1:3] if cz["id"] != "tilt"]
        out["headline"] = f"Fell {fall['walk_t']:.1f} s into the walk on {out['failure']['on']}: {main}" + (f" (after: {', '.join(extra)})" if extra else "") + "."
    elif out["failed"]:
        out["headline"] = "Did not fall but missed the success criteria: " + "; ".join(out["failure"]["detail"])
    else:
        out["headline"] = "Passed: no failure to explain."
    focus_end = fall["t"] + 0.5 if fall else t[-1]
    out["window"] = {"t_from": round(max(t[0], (fall["t"] - 4.0) if fall else t[0]), 2), "t_to": round(focus_end, 2)}
    return out
