import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { toCreasedNormals } from "three/addons/utils/BufferGeometryUtils.js";

const $ = (s) => document.querySelector(s);
const el = (tag, attrs = {}, ...kids) => {
  const n = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (k === "class") n.className = v; else if (k.startsWith("on")) n.addEventListener(k.slice(2), v);
    else if (v !== undefined && v !== null) n.setAttribute(k, v);
  }
  for (const c of kids.flat()) if (c !== null && c !== undefined) n.append(c.nodeType ? c : document.createTextNode(c));
  return n;
};
const api = async (path, opts = {}) => {
  const r = await fetch(path, { headers: { "content-type": "application/json" }, ...opts, body: opts.body ? JSON.stringify(opts.body) : undefined });
  const data = await r.json().catch(() => ({}));
  if (!r.ok) throw Object.assign(new Error(data?.detail?.message || data?.detail || r.statusText), { data });
  return data;
};

const KIND_DEF = { ramp: "Ramp", stairs: "Stairs", box: "BoxObstacle", friction_patch: "FrictionPatch", rough: "RoughTerrain" };
const KIND_COLOR = { ramp: "#d98c40", stairs: "#8c99b3", box: "#bf4d4d", friction_patch: "#73bff2", rough: "#80736a" };
const EXAMPLES = [
  "An icy sidewalk: 3 metres of black ice (friction 0.06) starting 1 m ahead, then dry concrete",
  "A steep 18 degree wet ramp up to a loading dock with no ramp down",
  "Five household stairs (17 cm risers, 28 cm treads) up to a landing and back down",
  "Rubble field: 4 m of broken concrete up to 8 cm high, with two loose bricks and a beam lying across the path",
  "Walk at 0.6 m/s across a polished floor with an oil spill, then turn left after 5 seconds",
];

let schema = null, spec = null, derived = null, lastPrompt = null, lastGeneration = null, parentRun = null;
let viewingRun = null, pollTimer = null;

// ── 3D viewer ──────────────────────────────────────────────────────────────
const viewer = $("#viewer");
const renderer = new THREE.WebGLRenderer({ antialias: true });
renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
viewer.append(renderer.domElement);
const scene = new THREE.Scene();
scene.background = new THREE.Color("#0a0e13");
const camera = new THREE.PerspectiveCamera(45, 1, 0.05, 200);
camera.up.set(0, 0, 1);
camera.position.set(-3, -6, 4);
const controls = new OrbitControls(camera, renderer.domElement);
controls.target.set(2.5, 0, 0);
controls.enableDamping = true;
scene.add(new THREE.HemisphereLight(0xdfe8ff, 0x1a1f26, 1.1));
const sun = new THREE.DirectionalLight(0xffffff, 1.4);
sun.position.set(-4, -6, 10);
scene.add(sun);
const grid = new THREE.GridHelper(40, 40, 0x2a3442, 0x1a222c);
grid.rotation.x = Math.PI / 2;
scene.add(grid);
const floor = new THREE.Mesh(new THREE.PlaneGeometry(40, 40), new THREE.MeshStandardMaterial({ color: 0x141a21, roughness: 1 }));
floor.position.z = -0.001;
scene.add(floor);
let envGroup = new THREE.Group(), runGroup = new THREE.Group();
scene.add(envGroup, runGroup);
// ── Robot: Go1 meshes (display only) posed by a baked gait loop ──
// The simulated robot is the pretrained Go2; this model follows the Go2's telemetry in replays.
const robot = new THREE.Group();   // world pose (spawn, or telemetry during a replay)
scene.add(robot);
const go1 = { bodies: [], gait: null, trunkZ: 0.28, ready: false };
const DT = { float32: Float32Array, uint16: Uint16Array, uint32: Uint32Array, int32: Int32Array, int16: Int16Array, uint8: Uint8Array };
const unpack = (p) => { const b = atob(p.b64), u = new Uint8Array(b.length); for (let i = 0; i < b.length; i++) u[i] = b.charCodeAt(i); return new DT[p.dtype](u.buffer); };
fetch("assets/go1_preview.json").then((r) => r.json()).then((a) => {
  const mat = new THREE.MeshStandardMaterial({ color: 0xb4bbc8, metalness: 0.35, roughness: 0.42 });
  const dark = new THREE.MeshStandardMaterial({ color: 0x3a3f48, metalness: 0.3, roughness: 0.5 });
  const geos = a.meshes.map((m) => {
    const g = new THREE.BufferGeometry();
    g.setAttribute("position", new THREE.BufferAttribute(unpack(m.vert), 3));
    g.setIndex(new THREE.BufferAttribute(unpack(m.face), 1));
    const out = toCreasedNormals(g, THREE.MathUtils.degToRad(40)); g.dispose(); return out;
  });
  go1.bodies = a.bodies.map(() => { const o = new THREE.Group(); robot.add(o); return o; });
  for (const g of a.geoms) {
    const m = new THREE.Mesh(geos[g.mesh], a.bodies[g.body].endsWith("calf") ? dark : mat);
    m.position.fromArray(g.pos); m.quaternion.set(g.quat[1], g.quat[2], g.quat[3], g.quat[0]);
    go1.bodies[g.body].add(m);
  }
  go1.gait = { ...a.gait, P: unpack(a.gait.pos), Q: unpack(a.gait.quat) };
  go1.trunkZ = a.trunk_height; go1.ready = true;
  setGait(0); placeRobot(0, 0, go1.trunkZ, 0, 0, 0);
}).catch((e) => console.warn("Go1 preview model unavailable", e));

function setGait(phase) {  // phase in gait frames (fractional, wraps)
  const g = go1.gait, n = g.frames, B = go1.bodies.length;
  const f0 = ((Math.floor(phase) % n) + n) % n, f1 = (f0 + 1) % n, w = phase - Math.floor(phase);
  const qa = new THREE.Quaternion(), qb = new THREE.Quaternion();
  for (let b = 0; b < B; b++) {
    const i0 = (f0 * B + b), i1 = (f1 * B + b);
    go1.bodies[b].position.set(g.P[i0 * 3] * (1 - w) + g.P[i1 * 3] * w, g.P[i0 * 3 + 1] * (1 - w) + g.P[i1 * 3 + 1] * w, g.P[i0 * 3 + 2] * (1 - w) + g.P[i1 * 3 + 2] * w);
    qa.set(g.Q[i0 * 4 + 1], g.Q[i0 * 4 + 2], g.Q[i0 * 4 + 3], g.Q[i0 * 4]);
    qb.set(g.Q[i1 * 4 + 1], g.Q[i1 * 4 + 2], g.Q[i1 * 4 + 3], g.Q[i1 * 4]);
    go1.bodies[b].quaternion.slerpQuaternions(qa, qb, w);
  }
}
function placeRobot(x, y, z, rollDeg, pitchDeg, yawDeg) {
  robot.position.set(x, y, z);
  const d = THREE.MathUtils.degToRad;
  robot.quaternion.setFromEuler(new THREE.Euler(d(rollDeg), d(pitchDeg), d(yawDeg), "ZYX"));
}

// Replay: trunk follows the Go2 telemetry; legs cycle the gait in proportion to distance walked.
const replay = { tel: null, t: 0, playing: false, phase: null, z0: 0, last: null };
function prepareReplay(tel) {
  replay.tel = tel; replay.t = 0; replay.playing = !!tel;
  $("#playback").classList.toggle("hidden", !tel);
  if (!tel) { if (go1.ready) { setGait(0); placeRobot(0, 0, go1.trunkZ, 0, 0, 0); } return; }
  const c = tel.columns, settled = c.phase.map((p, i) => (p === "settle" ? c.z[i] - c.terrain_z[i] : null)).filter((v) => v !== null);
  const sorted = settled.slice().sort((a, b) => a - b);
  replay.z0 = sorted.length ? sorted[sorted.length >> 1] : 0.3;  // Go2 nominal base clearance
  replay.phase = new Float32Array(c.t.length);
  let s = 0;
  for (let i = 1; i < c.t.length; i++) { s += Math.hypot(c.x[i] - c.x[i - 1], c.y[i] - c.y[i - 1]); replay.phase[i] = s; }
  $("#scrub").max = c.t[c.t.length - 1]; $("#scrub").step = 0.02;
  $("#btn-play").textContent = "❚❚";
}
function showReplayAt(t) {
  const c = replay.tel.columns, n = c.t.length;
  let i = Math.min(n - 1, Math.max(0, Math.round((t - c.t[0]) / (c.t[1] - c.t[0]))));
  const zOff = go1.trunkZ - replay.z0;  // the Go1 trunk sits a little lower than the Go2 base
  placeRobot(c.x[i], c.y[i], c.z[i] + zOff, c.roll_deg[i], c.pitch_deg[i], c.yaw_deg[i]);
  if (go1.ready) setGait(replay.phase[i] / go1.gait.distance_m * go1.gait.frames);
  $("#scrub").value = t;
  $("#scrub-label").textContent = `${t.toFixed(2)} s · ${c.phase[i]} · x ${c.x[i].toFixed(2)} m · tilt ${c.tilt_deg[i].toFixed(0)}°`;
}

function resize() {
  const w = viewer.clientWidth, h = viewer.clientHeight;
  renderer.setSize(w, h); camera.aspect = w / h; camera.updateProjectionMatrix();
}
new ResizeObserver(resize).observe(viewer);
(function loop(now) {
  if (replay.tel) {
    const c = replay.tel.columns, end = c.t[c.t.length - 1];
    if (replay.playing && replay.last !== null) { replay.t += (now - replay.last) / 1000; if (replay.t > end) replay.t = c.t[0]; }
    showReplayAt(Math.max(c.t[0], replay.t));
  }
  replay.last = now ?? null;
  controls.update(); renderer.render(scene, camera); requestAnimationFrame(loop);
})();

function drawEnvironment(prims, goalX) {
  scene.remove(envGroup); envGroup = new THREE.Group(); scene.add(envGroup);
  for (const p of prims) {
    const [sx, sy, sz] = p.size;
    const m = new THREE.Mesh(new THREE.BoxGeometry(sx, sy, Math.max(sz, 0.002)),
      new THREE.MeshStandardMaterial({ color: new THREE.Color(...p.color), roughness: p.role === "friction_patch" ? 0.15 : 0.8,
        metalness: p.role === "friction_patch" ? 0.3 : 0, transparent: p.role === "friction_patch", opacity: p.role === "friction_patch" ? 0.75 : 1 }));
    m.position.set(...p.center);
    m.rotation.set(0, -THREE.MathUtils.degToRad(p.pitch_deg), THREE.MathUtils.degToRad(p.yaw_deg), "ZYX");
    if (p.role !== "friction_patch" && p.role !== "rough") {
      m.add(new THREE.LineSegments(new THREE.EdgesGeometry(m.geometry), new THREE.LineBasicMaterial({ color: 0x000000, transparent: true, opacity: 0.35 })));
    }
    envGroup.add(m);
  }
  if (goalX !== null && goalX !== undefined) {
    const g = new THREE.Mesh(new THREE.PlaneGeometry(0.04, 4), new THREE.MeshBasicMaterial({ color: 0x39d98a }));
    g.position.set(goalX, 0, 0.01); envGroup.add(g);
    const post = new THREE.Mesh(new THREE.CylinderGeometry(0.02, 0.02, 0.8), new THREE.MeshBasicMaterial({ color: 0x39d98a }));
    post.rotation.x = Math.PI / 2; post.position.set(goalX, 2, 0.4); envGroup.add(post);
  }
}

let framedEnd = null;
const CLOSEUP = new URLSearchParams(location.search).get("view") === "robot";
function frame(endX) {
  if (CLOSEUP) { controls.target.set(0, 0, 0.2); camera.position.set(0.9, -1.1, 0.6); return; }
  const mid = Math.max(2.5, (endX || 0) / 2);
  if (framedEnd !== null && Math.abs(framedEnd - mid) < 0.5) return;
  framedEnd = mid;
  controls.target.set(mid, 0, 0);
  camera.position.set(mid - 2.5 - mid * 0.4, -(4 + mid * 0.9), 2.5 + mid * 0.45);
}

function drawRun(tel, fall) {
  scene.remove(runGroup); runGroup = new THREE.Group(); scene.add(runGroup);
  if (replay.tel !== tel) prepareReplay(tel);
  if (!tel) return;
  const c = tel.columns, pts = [];
  for (let i = 0; i < c.t.length; i += 2) pts.push(new THREE.Vector3(c.x[i], c.y[i], c.z[i]));
  runGroup.add(new THREE.Line(new THREE.BufferGeometry().setFromPoints(pts), new THREE.LineBasicMaterial({ color: 0xff4d6d })));
  if (fall) {
    const s = new THREE.Mesh(new THREE.SphereGeometry(0.12), new THREE.MeshBasicMaterial({ color: 0xff4d6d }));
    s.position.set(fall.x, fall.y, (fall.terrain_z || 0) + 0.15); runGroup.add(s);
  }
}

// ── Spec editor ────────────────────────────────────────────────────────────
const defOf = (name) => (name === "EnvironmentSpec" ? schema : schema.$defs[name]);
function propInfo(defName, key) {
  const p = defOf(defName).properties[key] || {};
  const types = p.anyOf ? p.anyOf.map((a) => a.type) : [p.type];
  const num = p.anyOf ? p.anyOf.find((a) => a.type === "number" || a.type === "integer") || {} : p;
  return { types, min: num.minimum, max: num.maximum, integer: types.includes("integer"), desc: p.description || "", nullable: types.includes("null") };
}
function field(defName, obj, key, onChange) {
  const info = propInfo(defName, key);
  const v = obj[key];
  let input;
  if (info.types.includes("boolean")) {
    input = el("input", { type: "checkbox" }); input.checked = !!v;
    input.addEventListener("change", () => { obj[key] = input.checked; onChange(); });
  } else if (info.types.includes("string")) {
    input = el("input", { type: "text", value: v ?? "" });
    input.addEventListener("change", () => { obj[key] = input.value; onChange(); });
  } else {
    input = el("input", { type: "number", step: info.integer ? 1 : "any", min: info.min, max: info.max, value: v ?? "", placeholder: info.nullable ? "ground" : "" });
    input.addEventListener("change", () => {
      obj[key] = input.value === "" && info.nullable ? null : (info.integer ? parseInt(input.value) : parseFloat(input.value)); onChange();
    });
  }
  const range = info.min !== undefined ? ` (${info.min}–${info.max})` : "";
  return el("div", { class: "field", title: info.desc + range }, el("label", {}, key.replace(/_/g, " ")), input);
}
function defaults(defName) {
  const out = {};
  for (const [k, p] of Object.entries(defOf(defName).properties)) if ("default" in p) out[k] = p.default;
  return out;
}

function renderEditor() {
  $("#spec-name").value = spec.name || "";
  $("#spec-desc").textContent = spec.description || "";
  const changed = () => { syncJson(); validateSoon(); };
  const g = $("#globals"); g.replaceChildren(
    field("Ground", spec.ground, "friction", changed), field("Ground", spec.ground, "restitution", changed),
    field("EnvironmentSpec", spec, "duration_s", changed), field("Success", spec.success, "goal_x_m", changed),
    field("Success", spec.success, "max_tilt_deg", changed));
  g.lastChild.previousSibling.querySelector("input").placeholder = "auto";
  $("#command").replaceChildren(...["vx", "vy", "wz"].map((k) => field("Command", spec.command, k, changed)));
  $("#schedule").replaceChildren(...spec.command_schedule.map((c, i) => el("div", { class: "feature" },
    el("div", { class: "head" }, `command change ${i + 1}`, el("button", { class: "ghost", onclick: () => { spec.command_schedule.splice(i, 1); renderEditor(); changed(); } }, "✕")),
    el("div", { class: "grid" }, ...["t_s", "vx", "vy", "wz"].map((k) => field("CommandChange", c, k, changed))))));
  $("#features").replaceChildren(...spec.features.map((f, i) => {
    const def = KIND_DEF[f.kind];
    const keys = Object.keys(defOf(def).properties).filter((k) => k !== "kind");
    for (const k of keys) if (!(k in f)) f[k] = defOf(def).properties[k].default ?? null;
    return el("div", { class: "feature", style: `border-left-color:${KIND_COLOR[f.kind]}` },
      el("div", { class: "head" }, `${i + 1}. ${f.kind.replace("_", " ")}`,
        el("button", { class: "ghost", onclick: () => { spec.features.splice(i, 1); renderEditor(); changed(); } }, "✕")),
      el("div", { class: "grid" }, ...keys.map((k) => field(def, f, k, changed))));
  }));
  if (!spec.features.length) $("#features").append(el("p", { class: "muted small" }, "No features: flat ground."));
  syncJson();
}
function syncJson() { $("#spec-json").value = JSON.stringify(spec, null, 2); }

let validateTimer = null;
function validateSoon() { clearTimeout(validateTimer); validateTimer = setTimeout(validate, 250); }
async function validate() {
  try {
    const out = await api("/api/validate", { method: "POST", body: { spec } });
    derived = out.derived;
    $("#spec-errors").classList.add("hidden");
    $("#spec-hash").textContent = `spec ${derived.spec_hash} · ${derived.collider_count} colliders`;
    $("#spec-warnings").replaceChildren(...derived.warnings.map((w) => el("div", {}, "⚠ " + w)));
    $("#btn-run").disabled = false;
    drawEnvironment(derived.primitives, derived.goal_x);
    frame(derived.course_end_x);
    if (!viewingRun || viewingRun.spec_hash !== derived.spec_hash) drawRun(null);
  } catch (e) {
    const errs = e.data?.detail?.errors;
    $("#spec-errors").textContent = errs ? errs.map((x) => `${x.loc}: ${x.msg}`).join("\n") : e.message;
    $("#spec-errors").classList.remove("hidden");
    $("#btn-run").disabled = true;
  }
}
function setSpec(s, { prompt = null, generation = null, parent = null } = {}) {
  spec = structuredClone(s); lastPrompt = prompt; lastGeneration = generation; parentRun = parent;
  renderEditor(); validate();
}

// ── Generation ────────────────────────────────────────────────────────────
async function generate(modify) {
  const prompt = $("#prompt").value.trim();
  if (!prompt) return;
  const btns = [$("#btn-generate"), $("#btn-refine")]; btns.forEach((b) => (b.disabled = true));
  $("#gen-status").innerHTML = '<span class="spinner"></span>asking the model…';
  try {
    const out = await api("/api/generate", { method: "POST", body: { prompt, current: modify ? spec : null } });
    const tries = out.attempts.length;
    setSpec(out.spec, { prompt: modify && lastPrompt ? `${lastPrompt}\n→ ${prompt}` : prompt, generation: { model: out.model, attempts: tries }, parent: modify ? parentRun : null });
    $("#gen-status").textContent = `✓ ${out.model}${tries > 1 ? ` (repaired after ${tries - 1} invalid draft${tries > 2 ? "s" : ""})` : ""}${(out.notes || []).length ? " · " + out.notes.join("; ") : ""}`;
  } catch (e) {
    $("#gen-status").textContent = "✕ " + e.message;
  } finally { btns.forEach((b) => (b.disabled = false)); }
}

// ── Runs ──────────────────────────────────────────────────────────────────
async function startRun() {
  $("#btn-run").disabled = true;
  try {
    const rec = await api("/api/runs", { method: "POST", body: { spec, prompt: lastPrompt, parent_run_id: parentRun, generation: lastGeneration } });
    showRun(rec.run_id); refreshHistory();
  } catch (e) { alert(e.message); } finally { $("#btn-run").disabled = false; }
}

const fmt = (v, d = 2) => (v === null || v === undefined ? "—" : typeof v === "number" ? v.toFixed(d) : String(v));
async function showRun(runId) {
  clearTimeout(pollTimer);
  const rec = await api(`/api/runs/${runId}`);
  viewingRun = rec;
  $("#result-empty").classList.add("hidden"); $("#result").classList.remove("hidden");
  $("#run-id").textContent = `${rec.run_id}${rec.antioch?.scenario_run_id ? " · " + rec.antioch.scenario_run_id : ""}`;
  const done = rec.status === "completed" || rec.status === "error";
  const v = $("#verdict");
  if (rec.status === "error") { v.className = "verdict error"; v.replaceChildren("Run error", el("small", {}, rec.error || "")); }
  else if (!done) {
    v.className = "verdict pending";
    const phase = rec.antioch?.phase ? ` · ${rec.antioch.phase}` : "";
    v.replaceChildren(el("span", {}, el("span", { class: "spinner" }), `Simulating on Antioch${phase}`), el("small", {}, rec.spec.name));
  } else {
    const pass = rec.verdict === "passed";
    v.className = `verdict ${pass ? "pass" : "fail"}`;
    const r = rec.results || {};
    const why = r.fell ? `fell at x=${fmt(r.fall?.x)} m after ${fmt(r.fall?.walk_t, 1)} s (${r.fall?.reason})` : r.reached_goal ? `reached x=${fmt(r.goal_x_m)} m in ${fmt(r.goal_time_s, 1)} s` : `stopped at x=${fmt(r.max_x_m)} m`;
    v.replaceChildren(pass ? "PASS" : (rec.verdict || "").toUpperCase(), el("small", {}, `${rec.spec.name} · ${why}`));
  }
  $("#run-log").replaceChildren(...(rec.log || []).map((l) => el("div", {}, `${l.t.slice(11, 19)}  ${l.msg}`)));
  $("#run-log").scrollTop = 1e9;
  $("#checks").replaceChildren(...(rec.checks || []).map((c) => el("div", { class: `check ${c.passed ? "ok" : "no"}` },
    el("span", { class: "mark" }, c.passed ? "✓" : "✕"), el("div", {}, el("div", {}, c.criterion), el("div", { class: "detail" }, c.detail || "")))));
  const r = rec.results || {};
  const metrics = done && rec.status === "completed" ? [
    ["progress x", fmt(r.progress_x_m), "m"], ["path length", fmt(r.path_m), "m"], ["mean speed", fmt(r.mean_speed_mps), "m/s"],
    ["max tilt", fmt(r.max_tilt_deg, 1), "°"], ["min clearance", fmt(r.min_clearance_m, 3), "m"], ["goal", fmt(r.goal_x_m), "m"],
    ["time to goal", fmt(r.goal_time_s, 1), "s"], ["yaw turned", fmt(r.total_yaw_deg, 0), "°"]] : [];
  $("#metrics").replaceChildren(...metrics.map(([k, val, u]) => el("div", { class: "metric" }, el("div", { class: "v" }, val, el("span", { class: "small muted" }, " " + u)), el("div", { class: "k" }, k))));
  const art = rec.artifacts || {};
  const url = (n) => `/api/runs/${rec.run_id}/artifacts/${encodeURIComponent(n)}`;
  const video = $("#video");
  if (art["video.mp4"]) { if (!video.src.endsWith(url("video.mp4"))) { video.src = url("video.mp4"); video.poster = art["video.jpg"] ? url("video.jpg") : ""; } video.classList.remove("hidden"); }
  else { video.removeAttribute("src"); video.classList.add("hidden"); }
  $("#snapshots").replaceChildren(...["overview.png", "settled.png", "mid_walk.png", "fall.png", "end.png"].filter((n) => art[n])
    .map((n) => el("figure", {}, el("a", { href: url(n), target: "_blank" }, el("img", { src: url(n), loading: "lazy" })), el("figcaption", {}, n))));
  $("#link-json").href = `/api/runs/${rec.run_id}`;
  $("#link-telemetry").href = art["telemetry.json"] ? url("telemetry.json") : "#";
  $("#link-telemetry").classList.toggle("hidden", !art["telemetry.json"]);
  $("#charts").replaceChildren();
  drawEnvironment(rec.derived_primitives, rec.derived?.goal_x);
  let tel = null;
  if (art["telemetry.json"]) {
    tel = await fetch(url("telemetry.json")).then((x) => x.json());
    drawRun(tel, r.fall); drawCharts(tel, rec);
  } else drawRun(null);
  if (done && rec.status === "completed" && tel) renderDebug(rec, tel).catch((e) => console.warn("debug panel", e));
  else $("#debug-card").classList.add("hidden");
  if (!done) pollTimer = setTimeout(() => showRun(runId), 3000); else refreshHistory();
}

function chart(title, t, series, { thresholds = [], markX = null } = {}) {
  const W = 300, H = 110, P = 4;
  const all = series.flatMap((s) => s.y).concat(thresholds.map((h) => h.y)).filter((v) => Number.isFinite(v));
  let lo = Math.min(...all), hi = Math.max(...all); if (hi - lo < 1e-6) { hi += 0.5; lo -= 0.5; }
  const t0 = t[0], t1 = t[t.length - 1];
  const X = (v) => P + ((v - t0) / (t1 - t0 || 1)) * (W - 2 * P), Y = (v) => H - P - ((v - lo) / (hi - lo)) * (H - 2 * P);
  const ns = "http://www.w3.org/2000/svg";
  const svg = document.createElementNS(ns, "svg"); svg.setAttribute("viewBox", `0 0 ${W} ${H}`); svg.setAttribute("preserveAspectRatio", "none");
  const line = (pts, color, dash) => { const p = document.createElementNS(ns, "polyline"); p.setAttribute("points", pts); p.setAttribute("fill", "none"); p.setAttribute("stroke", color); p.setAttribute("stroke-width", "1.5"); p.setAttribute("vector-effect", "non-scaling-stroke"); if (dash) p.setAttribute("stroke-dasharray", "4 3"); svg.append(p); };
  for (const h of thresholds) line(`${X(t0)},${Y(h.y)} ${X(t1)},${Y(h.y)}`, h.color, true);
  if (markX !== null) line(`${X(markX)},${P} ${X(markX)},${H - P}`, "#ff4d6d", true);
  for (const s of series) line(t.map((tt, i) => `${X(tt).toFixed(1)},${Y(s.y[i]).toFixed(1)}`).join(" "), s.color, s.dash);
  const legend = series.map((s) => `<span style="color:${s.color}">■</span> ${s.name}`).join("  ");
  const div = el("div", { class: "chart" }, el("div", { class: "t" }));
  div.firstChild.innerHTML = `${title} <span style="float:right">${lo.toFixed(2)} … ${hi.toFixed(2)}</span><br>${legend}`;
  div.append(svg); return div;
}
function drawCharts(tel, rec) {
  const c = tel.columns, s = rec.spec, fallT = rec.results?.fall?.t ?? null;
  $("#charts").replaceChildren(
    chart("position (m)", c.t, [{ name: "x", y: c.x, color: "#5b9dff" }, { name: "y", y: c.y, color: "#b48cff" }], { thresholds: rec.results?.goal_x_m ? [{ y: rec.results.goal_x_m, color: "#39d98a" }] : [], markX: fallT }),
    chart("speed (m/s)", c.t, [{ name: "speed", y: c.speed, color: "#5b9dff" }, { name: "cmd vx", y: c.cmd_vx, color: "#8b98a8", dash: true }], { markX: fallT }),
    chart("tilt (deg)", c.t, [{ name: "tilt", y: c.tilt_deg, color: "#f2bf33" }, { name: "pitch", y: c.pitch_deg, color: "#d98c40" }, { name: "roll", y: c.roll_deg, color: "#b48cff" }], { thresholds: [{ y: s.success.max_tilt_deg, color: "#ff4d6d" }], markX: fallT }),
    chart("height (m)", c.t, [{ name: "clearance", y: c.clearance, color: "#39d98a" }, { name: "terrain under feet", y: c.terrain_z, color: "#80736a" }], { thresholds: [{ y: s.success.min_clearance_m, color: "#ff4d6d" }], markX: fallT }),
  );
}

// ── Alloy debugging panel ──────────────────────────────────────────────────
let alloyStatus = null;
const kvs = (o) => Object.entries(o || {}).filter(([k, v]) => k !== "label" && v !== null && v !== "").map(([k, v]) => el("span", { class: "kv" }, `${k} ${v}`));
const sliceWin = (c, w) => { const idx = []; for (let i = 0; i < c.t.length; i++) if (c.t[i] >= w.t_from && c.t[i] <= w.t_to) idx.push(i); return idx; };

function evidenceCharts(tel, rec, an, win) {
  const c = tel.columns, idx = sliceWin(c, win), pick = (a) => idx.map((i) => a[i]);
  if (idx.length < 2) return [];
  const t = pick(c.t), fallT = rec.results?.fall?.t ?? null, out = [];
  const i0 = c.phase.indexOf("walk");
  const lat = c.lateral_err && c.lateral_err.some((v) => Math.abs(v) > 1e-9) ? c.lateral_err : c.y.map((y) => y - c.y[Math.max(0, i0)]);
  const edges = [];
  const lf = an.failure?.last_feature ?? an.failure?.surface?.feature;
  if (lf !== null && lf !== undefined && rec.spec.features[lf]?.width_m) { const f = rec.spec.features[lf]; edges.push({ y: f.center_y + f.width_m / 2, color: "#d98c40" }, { y: f.center_y - f.width_m / 2, color: "#d98c40" }); }
  out.push(chart("lateral position: y (m) · feature edges", t, [{ name: "y", y: pick(c.y), color: "#b48cff" }, { name: "lateral offset", y: pick(lat), color: "#5b9dff", dash: true }], { thresholds: edges, markX: fallT }));
  const sv = c.sched_vx || c.cmd_vx;
  out.push(chart("forward speed vs command (m/s)", t, [{ name: "vx", y: pick(c.vx), color: "#5b9dff" }, { name: "scheduled vx", y: pick(sv), color: "#8b98a8", dash: true },
    ...(c.sched_vx ? [{ name: "sent vx", y: pick(c.cmd_vx), color: "#39d98a", dash: true }] : [])], { markX: fallT }));
  out.push(chart("body attitude (deg)", t, [{ name: "roll", y: pick(c.roll_deg), color: "#b48cff" }, { name: "pitch", y: pick(c.pitch_deg), color: "#d98c40" }, { name: "tilt", y: pick(c.tilt_deg), color: "#f2bf33" }],
    { thresholds: [{ y: rec.spec.success.max_tilt_deg, color: "#ff4d6d" }], markX: fallT }));
  const yaw0 = c.yaw_deg[Math.max(0, i0)];
  out.push(chart("heading drift (deg)", t, [{ name: "yaw − start", y: pick(c.yaw_deg).map((v) => ((v - yaw0 + 540) % 360) - 180), color: "#5b9dff" }, ...(c.cmd_wz ? [{ name: "wz cmd ×57", y: pick(c.cmd_wz).map((v) => v * 57.3), color: "#8b98a8", dash: true }] : [])], { markX: fallT }));
  if (c.surface_friction) out.push(chart("surface under the robot: friction μ · terrain z (m)", t, [{ name: "μ", y: pick(c.surface_friction), color: "#73bff2" }, { name: "terrain z", y: pick(c.terrain_z), color: "#80736a" }], { markX: fallT }));
  if (tel.contacts?.force?.length) {
    const cols = ["#5b9dff", "#b48cff", "#39d98a", "#f2bf33"];
    out.push(chart("foot contact force (N)", t, tel.contacts.names.map((n, k) => ({ name: n, y: idx.map((i) => tel.contacts.force[i]?.[k] ?? 0), color: cols[k % 4] })), { markX: fallT }));
  }
  if (tel.leg_load?.force_n?.length) {
    const cols = ["#5b9dff", "#b48cff", "#39d98a", "#f2bf33"];
    out.push(chart("leg load: calf incoming joint force (N)", t, tel.leg_load.names.map((n, k) => ({ name: n, y: idx.map((i) => tel.leg_load.force_n[i]?.[k] ?? 0), color: cols[k % 4] })), { markX: fallT }));
  }
  if (tel.joints?.effort?.length) {
    const knees = tel.joints.names.map((n, k) => [n, k]).filter(([n]) => /calf|knee/i.test(n));
    const cols = ["#5b9dff", "#b48cff", "#39d98a", "#f2bf33"];
    if (knees.length) out.push(chart("calf joint effort (N·m)", t, knees.map(([n, k], j) => ({ name: n.replace(/_joint$/, ""), y: idx.map((i) => tel.joints.effort[i]?.[k] ?? 0), color: cols[j % 4] })), { markX: fallT }));
  }
  return out;
}

async function retestWith(rec, controller, title, source) {
  if (!confirm(`Rerun "${rec.spec.name}" on Antioch with the identical environment and controller:\n${JSON.stringify(controller)}`)) return;
  try {
    const nr = await api(`/api/runs/${rec.run_id}/retest`, { method: "POST", body: { controller, title, source } });
    await showRun(nr.run_id); refreshHistory(); $("#result-card").scrollIntoView({ behavior: "smooth" });
  } catch (e) { alert(e.message); }
}

function renderUpload(rec, an) {
  const up = an.alloy?.upload, st = alloyStatus || {};
  const box = $("#alloy-upload"); box.replaceChildren();
  const line = (label, val) => el("div", {}, el("span", { class: "muted" }, label + " "), val);
  if (up?.status === "uploaded" || up?.status === "already_uploaded") {
    box.append(line("Telemetry in Alloy Storage:", el("span", { class: "mono" }, up.prefix || up.path)),
      line("Files:", (up.files || []).map((f) => `${f.key.split("/").pop()} (${(f.size / 1024).toFixed(0)} KB)`).join(", ") || "—"),
      line("MCAP:", up.mcap_origin === "antioch" ? "written by the scenario on Antioch" : "converted locally from Antioch's telemetry.json"),
      line("Mission:", "none: SDK uploads did not appear as missions in this organisation (checked with Alloy's list_missions). Alloy's agent reads the file from Storage instead."));
    if (up.verified_keys) box.append(line("Verified by listing:", `${up.verified_keys.length} object(s)`));
  } else {
    box.append(line("Alloy upload:", up ? `${up.status}${up.error ? " · " + up.error : ""}` : "not uploaded yet"));
    if (!st.ready) box.append(el("div", { class: "muted" }, "Set ALLOY_API_KEY (Alloy → Data → API keys) and ALLOY_DATA_URL in .env, then restart the server."));
  }
  const btn = el("button", { class: "ghost small", onclick: async () => {
    btn.disabled = true; btn.textContent = "uploading…";
    try { await api(`/api/runs/${rec.run_id}/alloy/upload`, { method: "POST" }); } catch (e) { alert(e.message); }
    renderDebug(viewingRun, null, true);
  } }, up?.status === "uploaded" ? "Upload again" : "Upload to Alloy");
  btn.disabled = !st.ready || up?.status === "uploaded" || up?.status === "already_uploaded";
  box.append(el("div", { class: "row" }, btn));
}

// ── Alloy MCP: the app's own OAuth connection to Alloy's MCP server ────────
let mcpPoll = null;
function renderMCP(rec, st, job) {
  const box = $("#alloy-mcp"); box.replaceChildren();
  const line = (label, val) => el("div", {}, el("span", { class: "muted" }, label + " "), val);
  clearTimeout(mcpPoll); mcpPoll = null;
  const again = () => { mcpPoll = setTimeout(() => refreshMCP(rec), 2500); };
  box.append(line("Alloy MCP:", el("span", { class: "mono" }, st.server)));
  if (st.state === "awaiting_browser" && st.auth_url) {
    box.append(line("Waiting for you to sign in to Alloy in the browser.", el("a", { href: st.auth_url, target: "_blank", style: "margin-left:0" }, "Open the Alloy sign-in ↗")));
    again(); return;
  }
  if (st.state === "connecting") { box.append(el("div", { class: "step" }, "connecting…")); again(); return; }
  if (!st.signed_in) {
    if (st.error) box.append(el("div", { class: "muted" }, "✕ " + st.error));
    box.append(el("div", { class: "muted" }, "Sign in once so this app can ask Alloy's investigation agent directly (OAuth in the browser, no API key). The telemetry upload above still uses the API key."));
    const btn = el("button", { class: "primary small", onclick: () => connectAlloy(rec, btn) }, "Connect Alloy");
    box.append(el("div", { class: "row" }, btn)); return;
  }
  box.append(line("Signed in:", `${st.tools.length} tools${st.tools_listed_at ? " (listed " + st.tools_listed_at.replace("T", " ").slice(0, 16) + ")" : ""}`),
    el("div", { class: "tools mono" }, st.tools.join(" · ")));
  if (st.error) box.append(el("div", { class: "muted" }, "last error: " + st.error));
  if (job?.status === "running") {
    const secs = Math.round((Date.now() - Date.parse(job.started_at)) / 1000);
    box.append(el("div", { class: "step" }, `Alloy is investigating… ${job.step || ""} · ${secs} s`));
    if (job.progress) box.append(el("div", { class: "small" }, "Alloy: " + job.progress));
    again();
  } else if (job?.status === "needs_confirmation") {
    const c = job.confirmation || {};
    box.append(el("div", { class: "step" }, "Alloy wants your approval before it continues:"),
      el("div", { class: "small" }, job.message || ""),
      el("pre", { class: "mono small", style: "white-space:pre-wrap" }, `${c.tool || "?"} ${JSON.stringify(c.arguments || {}, null, 1)}`));
    const ok = el("button", { class: "primary small", onclick: async () => { ok.disabled = true; try { await api(`/api/runs/${rec.run_id}/alloy/confirm`, { method: "POST" }); } catch (e) { alert(e.message); } refreshMCP(rec); } }, "Approve this action");
    box.append(el("div", { class: "row" }, ok));
  } else if (job?.status === "error" || job?.status === "interrupted") {
    box.append(el("div", { class: "muted" }, `✕ last investigation ${job.status}: ${job.error || ""}`));
  } else if (job?.status === "done") {
    box.append(el("div", { class: "muted" }, `Last investigation finished ${job.finished_at.replace("T", " ").slice(0, 16)} (saved below).`));
  }
  const go = el("button", { class: "primary small", onclick: async () => {
    go.disabled = true;
    try { await api(`/api/runs/${rec.run_id}/alloy/investigate`, { method: "POST" }); } catch (e) { alert(e.message); }
    refreshMCP(rec);
  } }, job?.status === "done" ? "Investigate again with Alloy" : "Investigate with Alloy");
  go.disabled = job?.status === "running" || !st.request_tool;
  const off = el("button", { class: "ghost small", onclick: async () => { await api("/api/alloy/mcp/disconnect", { method: "POST" }); refreshMCP(rec); } }, "Disconnect");
  box.append(el("div", { class: "row" }, go, off));
  if (!st.request_tool) box.append(el("div", { class: "muted" }, "Alloy's server did not list its ask_alloy tool, so the app cannot send the brief. Use the manual fallback below."));
}

async function refreshMCP(rec) {
  if (viewingRun?.run_id !== rec.run_id) return;
  const [st, r] = await Promise.all([api("/api/alloy/mcp"), api(`/api/runs/${rec.run_id}`)]);
  if (viewingRun?.run_id !== rec.run_id) return;
  const job = r.alloy?.mcp_job, prev = $("#alloy-mcp").dataset.job;
  $("#alloy-mcp").dataset.job = job?.status || "";
  if (prev === "running" && job?.status !== "running") return renderDebug(viewingRun, null, true);  // show the findings
  renderMCP(rec, st, job);
}

async function connectAlloy(rec, btn) {
  btn.disabled = true; btn.textContent = "connecting…";
  const win = window.open("about:blank", "_blank");  // opened in the click so popup blockers allow it
  try {
    await api("/api/alloy/mcp/connect", { method: "POST" });
    for (let i = 0; i < 40; i++) {
      const st = await api("/api/alloy/mcp");
      if (st.auth_url) { if (win) win.location = st.auth_url; break; }
      if (st.signed_in || st.state === "error") { if (win) win.close(); break; }
      await new Promise((r) => setTimeout(r, 500));
    }
  } catch (e) { if (win) win.close(); alert(e.message); }
  refreshMCP(rec);
}

function renderFindings(rec, an) {
  const invs = an.alloy?.investigations || [];
  const box = $("#alloy-findings"); box.replaceChildren();
  if (!invs.length) { box.append(el("p", { class: "muted small" }, "No Alloy investigation saved for this run yet.")); return; }
  const inv = invs[invs.length - 1], p = inv.parsed || {};
  const f = el("div", { class: "finding" }, el("h4", {}, `Alloy investigation · ${inv.received_at.replace("T", " ").slice(0, 16)} · ${inv.source}`));
  if (inv.report_url) f.append(el("div", {}, el("a", { href: inv.report_url, target: "_blank", style: "margin-left:0" }, "Open the Alloy report ↗")));
  const charts = (inv.mcp?.links || []).filter((u) => u !== inv.report_url && u.includes("/artifacts/"));
  if (charts.length) f.append(el("div", { class: "small" }, "Alloy charts and evidence: ", ...charts.map((u, i) => el("a", { href: u, target: "_blank" }, `${u.includes("art_dl_") ? "download" : "chart " + (i + 1)} ↗`))));
  if (p.failure_time_s !== undefined) f.append(el("div", { class: "small" }, `Failure at ${p.failure_time_s} s into the walk`));
  if (p.summary) f.append(el("p", {}, p.summary));
  for (const c of p.causes || []) f.append(el("div", { class: "cause" }, el("div", { class: "ttl" }, c.title || ""), el("div", { class: "d" }, c.detail || "")));
  if ((p.evidence || []).length) f.append(el("div", { class: "evidence" }, ...(p.evidence || []).map((e) => el("div", { class: "ev" }, el("span", { class: "muted" }, "·"), el("span", { class: "sig" }, e.signal || ""), el("span", {}, e.observation || ""), el("span", { class: "tw" }, e.t_from !== undefined ? `${e.t_from}–${e.t_to} s` : "")))));
  for (const ch of p.controller_changes || []) {
    f.append(el("div", { class: "rec" }, el("div", { class: "ttl" }, ch.title || "controller change"), el("div", { class: "d" }, ch.rationale || ""), ...kvs(ch.controller),
      ch.valid ? el("div", { class: "row" }, el("button", { class: "primary small", onclick: () => retestWith(rec, ch.controller, `Alloy: ${ch.title || "change"}`, "alloy") }, "Apply & rerun on Antioch")) : el("div", { class: "muted small" }, ch.error ? "not applicable: " + ch.error : "")));
  }
  for (const x of p.follow_up_experiments || []) f.append(el("div", { class: "small" }, `▸ ${x.title || ""}${x.rationale ? " — " + x.rationale : ""}`));
  if (!inv.parsed) f.append(el("p", { class: "muted small" }, "No JSON block found in the answer; showing the text only."));
  f.append(el("details", {}, el("summary", {}, "full answer"), el("pre", { class: "mono small", style: "white-space:pre-wrap" }, inv.text)));
  box.append(f);
}

async function renderCompare(rec, an) {
  const box = $("#dbg-compare"); box.replaceChildren();
  let pair = null;
  if (rec.retest_of?.run_id) pair = [rec.retest_of.run_id, rec.run_id];
  else { const done = (an.retests || []).filter((r) => r.status === "completed"); if (done.length) pair = [rec.run_id, done[0].run_id]; }
  if (!pair) return;
  const cmp = await api(`/api/runs/${pair[0]}/compare/${pair[1]}`);
  const fmtv = (v) => (v === null || v === undefined ? "—" : typeof v === "boolean" ? (v ? "yes" : "no") : typeof v === "number" ? +v.toFixed(3) : v);
  const ctlTxt = (c) => (c && (c.label || Object.keys(c).some((k) => ["heading_kp", "lateral_kp"].includes(k) && c[k]))) ? (c.label || "custom") : "none";
  box.append(el("h3", {}, "Original vs improved (same environment)"),
    el("div", { class: "cmp-head" }, el("span", {}, `original ${pair[0]} · controller ${ctlTxt(cmp.original.controller)}`), el("span", {}, `improved ${pair[1]} · controller ${ctlTxt(cmp.improved.controller)}`)),
    cmp.same_environment ? "" : el("div", { class: "warnings" }, el("div", {}, "⚠ the two runs used different environment specs")),
    el("table", { class: "cmp" }, el("tr", {}, el("th", {}, "metric"), el("th", {}, "original"), el("th", {}, "improved"), el("th", {}, "Δ")),
      ...cmp.rows.filter((r) => r.original !== null || r.improved !== null).map((r) => el("tr", {}, el("td", {}, r.label), el("td", {}, fmtv(r.original)), el("td", {}, fmtv(r.improved)),
        el("td", { class: r.better === true ? "up" : r.better === false ? "down" : "" }, r.delta !== null ? (r.delta > 0 ? "+" : "") + fmtv(r.delta) : r.better === true ? "better" : r.better === false ? "worse" : "")))));
  if (cmp.improved.status !== "completed") box.append(el("p", { class: "muted small" }, "The improved run is still running."));
}

async function renderDebug(rec, tel, keepOpen = false) {
  const card = $("#debug-card");
  let an;
  try { an = await api(`/api/runs/${rec.run_id}/analysis`); } catch (e) { card.classList.add("hidden"); return; }
  if (viewingRun?.run_id !== rec.run_id) return;
  if (!tel) tel = await fetch(`/api/runs/${rec.run_id}/artifacts/telemetry.json`).then((x) => x.json());
  if (!alloyStatus) alloyStatus = (await api("/api/status")).alloy;
  card.classList.remove("hidden");
  const st = alloyStatus;
  $("#alloy-state").textContent = st.ready ? "Alloy SDK ready" : "Alloy not configured"; $("#alloy-state").className = `pill ${st.ready ? "ok" : "bad"}`;
  $("#dbg-headline").textContent = an.headline; $("#dbg-headline").className = `dbg-headline ${an.failed ? "" : "pass"}`;
  $("#dbg-timeline").replaceChildren(...an.timeline.map((e) => el("li", {}, el("span", { class: "tt" }, `${e.walk_t.toFixed(2)} s `), e.text)));
  if (!an.timeline.length) $("#dbg-timeline").append(el("li", { class: "muted" }, "nothing notable"));
  $("#dbg-causes").replaceChildren(...an.causes.map((c) => el("div", { class: "cause" }, el("div", { class: "ttl" }, c.title, el("span", { class: `conf ${c.confidence}` }, c.confidence)), el("div", { class: "d" }, c.detail),
    el("div", { class: "small muted" }, "evidence: " + c.evidence.join(", ")))));
  if (!an.causes.length) $("#dbg-causes").append(el("p", { class: "muted small" }, an.failed ? "No specific cause detected from the telemetry." : "—"));
  const win = { ...an.window };
  const drawWin = (w) => { $("#dbg-window").textContent = `sim time ${w.t_from.toFixed(1)}–${w.t_to.toFixed(1)} s (walk ${(w.t_from - (tel.settle_s || 1.5)).toFixed(1)}–${(w.t_to - (tel.settle_s || 1.5)).toFixed(1)} s)`; $("#dbg-charts").replaceChildren(...evidenceCharts(tel, rec, an, w)); };
  $("#dbg-evidence").replaceChildren(...an.evidence.map((e) => {
    const row = el("div", { class: "ev", title: "click to zoom the plots to this window" }, el("span", { class: "muted" }, e.id), el("span", { class: "sig" }, e.signal), el("span", {}, e.observation), el("span", { class: "tw" }, `${e.walk_t_from}–${e.walk_t_to} s`));
    row.onclick = () => { document.querySelectorAll(".ev.active").forEach((x) => x.classList.remove("active")); row.classList.add("active"); drawWin({ t_from: Math.max(tel.columns.t[0], e.t_from - 1), t_to: Math.min(tel.columns.t.at(-1), e.t_to + 1) }); };
    return row;
  }));
  drawWin(win);
  $("#dbg-recs").replaceChildren(...an.recommendations.map((r) => el("div", { class: "rec" }, el("div", { class: "ttl" }, r.title), el("div", { class: "d" }, r.rationale), ...kvs(r.controller),
    el("div", { class: "row" }, el("button", { class: "primary small", disabled: r.already_applied ? "" : null, onclick: () => retestWith(rec, r.controller, r.title, `analysis:${r.id}`) }, r.already_applied ? "already used in this run" : "Apply & rerun on Antioch")))));
  if (!an.recommendations.length) $("#dbg-recs").append(el("p", { class: "muted small" }, "None: the run passed."));
  $("#dbg-exps").replaceChildren(...an.experiments.map((x) => el("div", { class: "rec", style: "border-left-color:#5b9dff" }, el("div", { class: "ttl" }, x.title), el("div", { class: "d" }, x.rationale),
    el("div", { class: "row" }, el("button", { class: "ghost small", onclick: () => { setSpec(x.spec, { prompt: rec.prompt, generation: rec.generation, parent: rec.run_id }); window.scrollTo({ top: 0, behavior: "smooth" }); } }, "Load into the editor")))));
  if (!an.experiments.length) $("#dbg-exps").append(el("p", { class: "muted small" }, "—"));
  renderUpload(rec, an); renderFindings(rec, an);
  $("#alloy-mcp").dataset.job = an.alloy?.mcp_job?.status || ""; renderMCP(rec, an.alloy_mcp, an.alloy?.mcp_job);
  const b = await api(`/api/runs/${rec.run_id}/alloy/brief`);
  $("#alloy-brief").value = b.brief;
  $("#link-mcap").href = b.mcap_url || "#"; $("#link-mcap").classList.toggle("hidden", !b.mcap_url);
  $("#link-alloy-app").classList.toggle("hidden", !st.app_url); if (st.app_url) $("#link-alloy-app").href = st.app_url;
  $("#alloy-manual-why").textContent = "If you'd rather not connect the app, paste this brief into Alloy (web chat, or an AI tool signed in to Alloy's MCP such as Claude Code), then paste the answer back here. A signed-in tool can also POST it to /api/runs/" + rec.run_id + "/alloy/investigation (tools/alloy_investigation.py).";
  if (!keepOpen) $("#alloy-manual").open = false;
  $("#dbg-source").textContent = an.source + ` · telemetry ${an.telemetry_schema}`;
  renderCompare(rec, an).catch((e) => console.warn("compare", e));
}

$("#btn-copy-brief").onclick = async () => { await navigator.clipboard.writeText($("#alloy-brief").value).catch(() => { $("#alloy-brief").select(); document.execCommand("copy"); }); $("#btn-copy-brief").textContent = "copied ✓"; setTimeout(() => ($("#btn-copy-brief").textContent = "Copy brief"), 1500); };
$("#btn-save-investigation").onclick = async () => {
  if (!viewingRun) return;
  const text = $("#alloy-answer").value.trim();
  if (!text) { $("#alloy-save-status").textContent = "paste Alloy's answer first"; return; }
  try {
    const out = await api(`/api/runs/${viewingRun.run_id}/alloy/investigation`, { method: "POST", body: { text, report_url: $("#alloy-report-url").value.trim() || null } });
    $("#alloy-save-status").textContent = out.parsed ? "saved ✓ (JSON block imported)" : "saved ✓ (no JSON block found; text only)";
    $("#alloy-answer").value = ""; $("#alloy-report-url").value = "";
    renderDebug(viewingRun, null, true);
  } catch (e) { $("#alloy-save-status").textContent = "✕ " + e.message; }
};

async function refreshHistory() {
  const runs = await api("/api/runs");
  $("#history").replaceChildren(...(runs.length ? runs.map((r) => {
    const badge = r.status === "completed" ? r.verdict : r.status;
    return el("div", { class: "hist", onclick: () => showRun(r.run_id) },
      el("div", {}, el("div", { class: "name" }, r.name || "(unnamed)"), el("div", { class: "sub" }, `${r.created_at.replace("T", " ").slice(0, 19)} · ${r.run_id}${r.parent_run_id ? " · from " + r.parent_run_id : ""}${r.controller && r.controller !== "none" ? " · controller: " + r.controller : ""}${r.alloy === "uploaded" ? " · in Alloy" : ""}`)),
      el("span", { class: `badge ${badge}` }, badge + (r.fell ? " · fell" : "")));
  }) : [el("p", { class: "muted small" }, "No runs yet.")]));
}

// ── Wiring ────────────────────────────────────────────────────────────────
$("#btn-generate").onclick = () => generate(false);
$("#btn-refine").onclick = () => generate(true);
$("#prompt").addEventListener("keydown", (e) => { if (e.key === "Enter" && (e.metaKey || e.ctrlKey)) generate(false); });
$("#btn-run").onclick = startRun;
$("#btn-refresh").onclick = refreshHistory;
$("#btn-play").onclick = () => { replay.playing = !replay.playing; $("#btn-play").textContent = replay.playing ? "❚❚" : "▶"; };
$("#scrub").oninput = () => { replay.playing = false; $("#btn-play").textContent = "▶"; replay.t = parseFloat($("#scrub").value); };
$("#spec-name").onchange = () => { spec.name = $("#spec-name").value; syncJson(); validateSoon(); };
$("#btn-add-feature").onclick = () => {
  const kind = $("#new-feature").value, f = { kind, ...defaults(KIND_DEF[kind]) };
  if (kind === "box") Object.assign(f, { x: 2.5, y: 0 });
  spec.features.push(f); renderEditor(); validateSoon();
};
$("#btn-add-change").onclick = () => { spec.command_schedule.push({ t_s: Math.round(spec.duration_s / 2), ...spec.command }); renderEditor(); validateSoon(); };
$("#btn-apply-json").onclick = () => { try { setSpec(JSON.parse($("#spec-json").value), { prompt: lastPrompt, generation: lastGeneration, parent: parentRun }); } catch (e) { alert("Invalid JSON: " + e.message); } };
$("#btn-rerun").onclick = () => { if (viewingRun) { setSpec(viewingRun.spec, { prompt: viewingRun.prompt, generation: viewingRun.generation, parent: viewingRun.run_id }); window.scrollTo({ top: 0, behavior: "smooth" }); } };

(async function init() {
  schema = await api("/api/schema");
  const presets = await api("/api/presets");
  $("#examples").replaceChildren(...EXAMPLES.map((t) => el("span", { class: "chip", onclick: () => { $("#prompt").value = t; } }, t.length > 46 ? t.slice(0, 44) + "…" : t)));
  $("#presets").replaceChildren(el("span", { class: "muted small" }, "presets:"), ...Object.entries(presets).map(([k, s]) => el("span", { class: "chip preset", onclick: () => setSpec(s, { prompt: null }) }, k)));
  const want = new URLSearchParams(location.search).get("preset");
  setSpec(presets[want] || presets.flat);
  refreshHistory();
  const runParam = new URLSearchParams(location.search).get("run");  // deep link: ?run=<run_id>
  if (runParam) showRun(runParam).then(() => $("#result-card").scrollIntoView()).catch((e) => console.warn("run", e));
  api("/api/status").then((s) => {
    $("#pill-openai").textContent = s.openai ? `OpenAI · ${s.openai_model}` : "OpenAI key missing"; $("#pill-openai").className = `pill ${s.openai ? "ok" : "bad"}`;
    $("#pill-antioch").textContent = s.antioch ? "Antioch signed in" : "Antioch not signed in"; $("#pill-antioch").className = `pill ${s.antioch ? "ok" : "bad"}`;
    $("#pill-antioch").title = (s.antioch_detail || []).join("\n");
    alloyStatus = s.alloy;
  });
})();
