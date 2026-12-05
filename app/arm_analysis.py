"""Failure analysis for SO-101 pick-and-place runs, from the recorded telemetry (the arm's analysis.py).

Same output shape as app/analysis.py so the debugging panel renders both: headline, failure,
timeline, causes (with evidence ids), evidence (signal, observation, time window), recommendations
(ArmControllerConfig changes), experiments (one task variable changed, each a valid ArmTaskSpec),
metrics, window. Time is simulation time from the start of the trial (there is no settle offset).
Every number comes from the run's telemetry or results; the grip-force estimate is labelled as one.
"""

from __future__ import annotations

import math

from app.paths import ROOT  # noqa: F401  (puts scenarios/ on sys.path)

import arm_controller as actl  # noqa: E402
import arm_spec as asp  # noqa: E402
import so101_kin as kin  # noqa: E402

ANALYSIS_SCHEMA = "terrain-trials.arm-analysis/v1"
JAW_FRICTION_ASSUMED = 0.5  # the asset's jaws carry no physics material; PhysX's default (0.5) applies
JAW_LEVER_M = 0.085         # gripper joint to the jaw pad centre, from the collision mesh (approx.)


def _phase_spans(c: dict) -> dict:
    spans: dict[str, list] = {}
    for i, ph in enumerate(c.get("phase") or []):
        s = spans.setdefault(ph, [i, i])
        s[1] = i
    return spans


def metrics(record: dict, tel: dict | None) -> dict:
    r = record.get("results") or {}
    m = {"success": r.get("success"), "failure_kind": r.get("failure_kind"), "lifted": r.get("lifted"), "drops": r.get("drops"),
         "max_cube_height_m": r.get("max_cube_height_m"), "max_slip_m": r.get("max_slip_m"),
         "final_target_dist_m": r.get("final_target_dist_m"), "pushed_before_close_m": r.get("pushed_before_close_m"),
         "max_fk_mismatch_m": r.get("max_fk_mismatch_m"), "final_tilt_deg": r.get("final_tilt_deg"), "duration_s": r.get("duration_s")}
    if tel and tel.get("columns"):
        c = tel["columns"]
        spans = _phase_spans(c)
        held = [i for i, h in enumerate(c.get("held") or []) if h]
        if held:
            m["held_s"] = round(len(held) / float(tel.get("rate_hz") or 60), 2)
            eff = [abs(c["gripper_effort"][i]) for i in held if c["phase"][i] in ("lift", "transport", "lower")]
            if eff:
                m["mean_grip_effort_nm"] = round(sum(eff) / len(eff), 4)
        if "transport" in spans and tel.get("joints", {}).get("velocity"):
            a, b = spans["transport"]
            v = tel["joints"]["velocity"][a:b + 1]
            if v:
                m["peak_transport_joint_speed"] = round(max(max(abs(x) for x in row[:5]) for row in v), 3)
        se = [c["site_err"][i] for i, ph in enumerate(c["phase"]) if ph in ("descend", "refine", "lower")]
        if se:
            m["max_site_tracking_err_m"] = round(max(se), 4)
    return m


COMPARE = [  # key, label, higher_is_better
    ("success", "placed successfully", True), ("lifted", "cube lifted", True), ("drops", "drops", False),
    ("final_target_dist_m", "final distance to target (m)", False), ("max_slip_m", "max slip in the gripper (m)", False),
    ("pushed_before_close_m", "cube pushed before closing (m)", False), ("max_cube_height_m", "max cube height (m)", None),
    ("held_s", "time held (s)", None), ("mean_grip_effort_nm", "mean grip torque (N·m)", None),
    ("peak_transport_joint_speed", "peak transport joint speed (rad/s)", None),
    ("max_site_tracking_err_m", "max grasp-site tracking error (m)", False), ("final_tilt_deg", "final cube tilt (°)", False),
    ("duration_s", "duration (s)", None),
]


def compare(a: dict, b: dict) -> list[dict]:
    rows = []
    for key, label, hib in COMPARE:
        va, vb = a.get(key), b.get(key)
        delta, better = None, None
        if isinstance(va, bool) or isinstance(vb, bool):
            if va is not None and vb is not None and va != vb and hib is not None:
                better = (vb is True) == hib
        elif isinstance(va, (int, float)) and isinstance(vb, (int, float)):
            delta = round(vb - va, 4)
            if hib is not None and abs(delta) > 1e-9:
                better = (delta > 0) == hib
        rows.append({"metric": key, "label": label, "original": va, "improved": vb, "delta": delta, "better": better})
    return rows


def analyse(record: dict, tel: dict) -> dict:
    spec = asp.parse(record["spec"])
    r = record.get("results") or {}
    c = tel.get("columns") or {}
    t = c.get("t") or []
    events = r.get("events") or tel.get("events") or []
    out = {"schema": ANALYSIS_SCHEMA, "source": "Terrain Trials arm telemetry analysis (computed locally from the recorded telemetry; not Alloy)",
           "telemetry_schema": tel.get("schema"), "run_id": record["run_id"], "failed": not r.get("success"),
           "metrics": metrics(record, tel), "evidence": [], "causes": [], "recommendations": [], "experiments": [], "timeline": []}
    if not t:
        out["headline"] = "No arm telemetry recorded."
        out["window"] = {"t_from": 0, "t_to": 0}
        return out
    ev = out["evidence"]

    def evidence(signal, observation, t0, t1, **vals):
        eid = f"e{len(ev) + 1}"
        ev.append({"id": eid, "signal": signal, "observation": observation, "t_from": round(t0, 2), "t_to": round(t1, 2),
                   "walk_t_from": round(t0, 2), "walk_t_to": round(t1, 2), **vals})
        return eid

    def cause(cid, title, detail, confidence, eids):
        out["causes"].append({"id": cid, "title": title, "detail": detail, "confidence": confidence, "evidence": [e for e in eids if e]})

    spans = _phase_spans(c)
    ph_t = lambda name: (t[spans[name][0]], t[spans[name][1]]) if name in spans else None  # noqa: E731
    first = lambda kind: next((e for e in events if e.get("type") == kind), None)  # noqa: E731
    w = spec.cube.size_m
    kind = r.get("failure_kind")
    cfg = actl.parse(record.get("controller") or {})
    contact_deg = math.degrees(kin.contact_angle(w))
    close_cmd = contact_deg - cfg.squeeze_deg

    for e in events:
        if e["type"] in ("closing", "closed", "lift_check", "drop", "releasing", "timeout", "unreachable"):
            desc = {"closing": "gripper starts closing", "closed": f"gripper settled at {e.get('gripper_deg')}° (contact at {e.get('contact_deg')}°)",
                    "lift_check": f"lift check: cube {e.get('cube_height', 0) * 100:.1f} cm up ({'lifted' if e.get('lifted') else 'NOT lifted'})",
                    "drop": f"cube left the gripper during {e.get('phase')}", "releasing": "gripper opens over the target",
                    "timeout": "time limit reached", "unreachable": "a planned pose was out of reach"}[e["type"]]
            out["timeline"].append({"walk_t": e["t"], "text": desc})

    # ── what happened ───────────────────────────────────────────────────────
    closing, closed, lift_ev, drop = first("closing"), first("closed"), first("lift_check"), first("drop")
    if kind == "unreachable":
        u = first("unreachable") or {}
        eid = evidence("IK", f"no top-down solution at ({u.get('x')}, {u.get('y')}, {u.get('z')}) m, error {u.get('ik_error_m')} m", u.get("t", 0), u.get("t", 0))
        cause("reach", "Pose out of reach", "The planned grasp or carry pose has no top-down IK solution for the 5-DOF arm.", "strong", [eid])
    if closing and (r.get("pushed_before_close_m") or 0) > 0.008:
        span = ph_t("descend") or (closing["t"], closing["t"])
        eid = evidence("/object/cube x,y", f"cube moved {r['pushed_before_close_m'] * 100:.1f} cm before the gripper closed", span[0], closing["t"])
        cause("pushed", "The gripper pushed the cube while approaching",
              "A jaw touched the cube during the descent or refinement and slid it away from where the grasp was planned.", "strong", [eid])
    if closing and closing.get("cube_site_dist", 0) > 0.012:
        eid = evidence("/object/cube vs /so101/grasp_site", f"cube centre {closing['cube_site_dist'] * 100:.1f} cm from the grasp site when closing", closing["t"], closing["t"])
        e2 = None
        if (r.get("max_fk_mismatch_m") or 0) > 0.005:
            e2 = evidence("/so101/grasp_site fk_err_m", f"measured grasp site differs from the kinematic model by up to {r['max_fk_mismatch_m'] * 100:.1f} cm", t[0], t[-1])
        cause("misaligned", "Grasp site not centred on the cube",
              "The jaws closed off-centre, so the moving jaw met the cube's edge or missed it." + (" The arm's kinematic model and the simulated arm disagree, which offsets every target." if e2 else ""),
              "strong" if closing["cube_site_dist"] > 0.02 else "moderate", [eid, e2])
    if closed and kind in ("missed_grasp", "dropped"):
        gdeg = closed.get("gripper_deg")
        if gdeg is not None and gdeg < contact_deg - 2.5:
            eid = evidence("/so101/gripper angle_deg", f"jaws closed to {gdeg}°, past the {contact_deg:.1f}° at which they would touch a {w * 100:.1f} cm cube: nothing between them", closed["t"], closed["t"])
            cause("closed_empty", "The jaws closed on nothing", "The gripper reached its commanded angle without meeting the cube.", "strong", [eid])
        elif gdeg is not None:
            # friction grasp budget: two contacts, normal force from the gripper torque (estimate)
            held_eff = [abs(c["gripper_effort"][i]) for i in range(len(t)) if c["phase"][i] in ("close", "lift") and c["held"][i]]
            torque = max(held_eff) if held_eff else None
            weight = spec.cube.mass_kg * 9.81
            mu = (spec.cube.friction + JAW_FRICTION_ASSUMED) / 2
            if torque:
                normal = torque / JAW_LEVER_M
                budget = 2 * mu * normal
                eid = evidence("/so101/gripper effort", f"grip torque ~{torque:.3f} N·m ≈ {normal:.2f} N squeeze (estimate) → friction budget {budget:.2f} N vs cube weight {weight:.2f} N (μ≈{mu:.2f}, assumed jaw μ {JAW_FRICTION_ASSUMED})",
                               closed["t"], (lift_ev or closed)["t"])
                if budget < 1.5 * weight:
                    cause("weak_grip", "Grip too weak for the cube's weight and friction",
                          f"With μ≈{mu:.2f} the jaws need about {weight / (2 * mu):.2f} N of squeeze to hold {spec.cube.mass_kg * 1000:.0f} g; the measured gripper torque gives roughly {normal:.2f} N.",
                          "moderate", [eid])
    if kind == "missed_grasp" and lift_ev:
        eid = evidence("/object/cube height_above_support_m", f"cube {lift_ev.get('cube_height', 0) * 100:.1f} cm up after a {lift_ev.get('wanted', 0) * 100:.1f} cm lift", (ph_t("lift") or (lift_ev["t"],))[0], lift_ev["t"])
        if not any(cz["id"] in ("pushed", "misaligned", "closed_empty", "weak_grip") for cz in out["causes"]):
            cause("slipped_on_lift", "The cube stayed on the table when the arm lifted",
                  "The jaws were closed but the cube did not come up with them: it slipped out at the start of the lift.", "moderate", [eid])
        else:
            out["causes"][-1]["evidence"].append(eid)
    if drop:
        i_drop = min(range(len(t)), key=lambda i: abs(t[i] - drop["t"]))
        lo = max(0, i_drop - 90)
        dist = c["cube_site_dist"][lo:i_drop + 1]
        eid = evidence("/object/cube dist_to_grasp_site_m", f"cube-to-site distance grew from {min(dist) * 100:.1f} to {dist[-1] * 100:.1f} cm before it fell (slip in the jaws)", t[lo], drop["t"])
        e2 = None
        if out["metrics"].get("peak_transport_joint_speed"):
            e2 = evidence("/so101/joint_states velocity", f"joints moved at up to {out['metrics']['peak_transport_joint_speed']:.2f} rad/s during transport", *(ph_t("transport") or (drop["t"], drop["t"])))
        cause("drop", f"Dropped during {drop.get('phase')}",
              "The cube slid out of the jaws while being carried: the inertial load of the move exceeded the friction grip.", "strong", [eid, e2])
    if kind in ("off_target", "not_resting") or (kind is None and r.get("final_target_dist_m", 0) > 0.6 * spec.target.tolerance_m):
        rel = first("releasing")
        i_rel = min(range(len(t)), key=lambda i: abs(t[i] - rel["t"])) if rel else len(t) - 1
        off_rel = c["target_dist_xy"][i_rel]
        eid = evidence("/object/cube dist_to_target_xy_m", f"{off_rel * 100:.1f} cm from the target at release, {r.get('final_target_dist_m', 0) * 100:.1f} cm at the end", t[i_rel], t[-1])
        moved_after = r.get("final_target_dist_m", 0) - off_rel
        if moved_after > 0.008:
            cause("moved_after_release", "The cube shifted after release", "It was dragged or knocked as the jaws opened or the arm retreated.", "moderate", [eid])
        else:
            cause("placed_off", "Carried to the wrong spot", "The cube was offset in the jaws (or the arm missed the target), so it was set down off target.", "moderate", [eid])
    if kind == "tipped_over":
        eid = evidence("/object/cube tilt_deg", f"final tilt {r.get('final_tilt_deg')}°", t[-1], t[-1])
        cause("tipped", "The cube tipped over", "It was released while tilted or was knocked over.", "moderate", [eid])
    if kind == "timeout":
        eid = evidence("/task/phase", f"still in '{c['phase'][-1]}' at the {spec.duration_s:.0f} s limit", t[-1], t[-1])
        cause("timeout", "Ran out of time", "The sequence did not finish within duration_s.", "strong", [eid])

    # ── recommendations (scripted controller knobs) ─────────────────────────
    ids = {cz["id"] for cz in out["causes"]}
    recs = out["recommendations"]
    if ids & {"pushed", "misaligned", "closed_empty"}:
        recs.append({"id": "careful_approach", "title": "Approach slower, wider and with correction",
                     "rationale": "A slower descent with the jaws open wider gives the measured-error refinement time to centre the grasp before the jaws touch the cube.",
                     "controller": {"descend_speed": round(max(0.01, cfg.descend_speed / 2), 3), "open_deg": min(60.0, cfg.open_deg + 10), "refine": True,
                                    "approach_height_m": min(0.12, cfg.approach_height_m + 0.02), "label": "careful approach"},
                     "addresses": sorted(ids & {"pushed", "misaligned", "closed_empty"})})
    if ids & {"weak_grip", "slipped_on_lift", "drop"}:
        recs.append({"id": "firm_grip", "title": "Grip harder",
                     "rationale": "More squeeze past first contact and a stiffer gripper drive raise the normal force, and with it the friction that holds the cube.",
                     "controller": {"squeeze_deg": min(30.0, cfg.squeeze_deg + 8), "grip_gain_scale": round(min(6.0, cfg.grip_gain_scale * 2.5), 2),
                                    "close_dwell_s": max(cfg.close_dwell_s, 1.0), "label": "firm grip"},
                     "addresses": sorted(ids & {"weak_grip", "slipped_on_lift", "drop"})})
    if "drop" in ids:
        recs.append({"id": "gentle_carry", "title": "Carry slower and lower, with a firm grip",
                     "rationale": "Lower joint speeds cut the inertial load on a friction grasp during transport; a lower carry height shortens any fall.",
                     "controller": {"move_speed": round(max(0.15, cfg.move_speed * 0.5), 2), "lift_height_m": max(0.03, round(cfg.lift_height_m * 0.6, 3)),
                                    "squeeze_deg": min(30.0, cfg.squeeze_deg + 8), "grip_gain_scale": round(min(6.0, cfg.grip_gain_scale * 2.5), 2),
                                    "label": "gentle carry + firm grip"},
                     "addresses": ["drop"]})
    if ids & {"placed_off", "moved_after_release", "tipped"}:
        recs.append({"id": "gentle_place", "title": "Place slowly and release gently",
                     "rationale": "Slower lowering and a slower retreat leave the cube where it was set down.",
                     "controller": {"descend_speed": round(max(0.01, cfg.descend_speed / 2), 3), "move_speed": round(max(0.15, cfg.move_speed * 0.7), 2),
                                    "refine": True, "label": "gentle place"},
                     "addresses": sorted(ids & {"placed_off", "moved_after_release", "tipped"})})
    if "timeout" in ids:
        recs.append({"id": "faster", "title": "Move faster", "rationale": "The sequence ran out of time.",
                     "controller": {"move_speed": min(2.5, cfg.move_speed * 1.5), "descend_speed": min(0.12, cfg.descend_speed * 1.5), "label": "faster"},
                     "addresses": ["timeout"]})
    if out["failed"] and not recs and kind != "unreachable":
        recs.append({"id": "firm_grip", "title": "Grip harder", "rationale": "Generic first change for a friction grasp.",
                     "controller": {"squeeze_deg": min(30.0, cfg.squeeze_deg + 8), "grip_gain_scale": round(min(6.0, cfg.grip_gain_scale * 2.5), 2), "label": "firm grip"},
                     "addresses": []})
    if not out["failed"]:
        recs.clear()
    cur = record.get("controller") or {}
    defaults = actl.ArmControllerConfig().model_dump()
    for rc in recs:
        rc["already_applied"] = all(cur.get(k, defaults.get(k)) == v for k, v in rc["controller"].items() if k != "label")

    # ── experiments: one task variable at a time ────────────────────────────
    base = spec.model_dump(mode="json")

    def variant(title, rationale, patch):
        s = {**base, **{k: ({**base[k], **v} if isinstance(v, dict) else v) for k, v in patch.items()}}
        s["name"] = (spec.name + " · " + title)[:120]
        try:
            asp.parse(s)
        except Exception:
            return
        out["experiments"].append({"title": title, "rationale": rationale, "spec": s})

    if out["failed"]:
        if spec.cube.friction < 1.0:
            variant(f"cube μ {min(1.2, round(spec.cube.friction * 2, 2))}", "Isolates friction: same cube, grippier surface.", {"cube": {"friction": min(1.2, round(spec.cube.friction * 2, 2))}})
        if spec.cube.mass_kg > 0.015:
            variant(f"cube {round(spec.cube.mass_kg * 500)} g", "Isolates weight: half the mass.", {"cube": {"mass_kg": round(spec.cube.mass_kg / 2, 4)}})
        if abs(spec.cube.size_m - 0.025) > 0.003:
            variant("2.5 cm cube", "Isolates size: the size the gripper handles best.", {"cube": {"size_m": 0.025}})
        if spec.target.platform_height_m > 0:
            variant("target on the table", "Isolates the block: same target without the platform.", {"target": {"platform_height_m": 0.0}})
        if math.hypot(spec.cube.x_m, spec.cube.y_m) > 0.27:
            variant("cube closer to the base", "Isolates reach: the same pick 6 cm closer.", {"cube": {"x_m": round(spec.cube.x_m - 0.06, 3)}})
        if spec.cube.yaw_deg:
            variant("cube square to the arm", "Isolates the cube's rotation.", {"cube": {"yaw_deg": 0.0}})

    # ── headline, failure, window ───────────────────────────────────────────
    nice = {"missed_grasp": "missed the grasp", "dropped": "dropped the cube", "off_target": "placed it off target", "tipped_over": "the cube tipped over",
            "timeout": "ran out of time", "unreachable": "a pose was out of reach", "not_resting": "the cube was still moving at the end"}
    focus = drop or (closing if kind == "missed_grasp" else None) or first("releasing") or {"t": t[-1]}
    out["failure"] = {"kind": kind, "t": focus.get("t"), "detail": [nice.get(kind, kind or "")], "on": "the table"}
    out["timeline"].sort(key=lambda e: e["walk_t"])
    if out["failed"]:
        main = out["causes"][0]["title"] if out["causes"] else "no specific cause found in the telemetry"
        out["headline"] = f"Failed: {nice.get(kind, kind)} — {main}."
    else:
        out["headline"] = f"Placed: the cube ended {r.get('final_target_dist_m', 0) * 100:.1f} cm from the target (tolerance {spec.target.tolerance_m * 100:.1f} cm)."
    ft = focus.get("t") or t[-1]
    out["window"] = {"t_from": round(max(t[0], ft - 4.0), 2), "t_to": round(min(t[-1], ft + 2.0), 2)}
    return out
