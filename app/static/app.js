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
let robotKind = new URLSearchParams(location.search).get("robot") || localStorage.getItem("robot") || "go2";
if (!["go2", "so101"].includes(robotKind)) robotKind = "go2";
document.body.dataset.robot = robotKind;
const EXAMPLES_ARM = [
  "Pick up a 2 cm wooden cube and put it on the green mat to the left",
  "A heavy steel cube (3 cm, 120 g) moved 10 cm to the right",
  "A glossy plastic cube that is hard to grip, placed onto a 4 cm block",
  "Pick a rubber cube from the far edge of the reach and bring it close",
  "A small 1.6 cm cube rotated 30 degrees on a glass table",
];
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
const replay = { tel: null, t: 0, playing: false, arm: false, phase: null, z0: 0, last: null };
function prepareReplay(tel) {
  replay.arm = false; replay.tel = tel; replay.t = 0; replay.playing = !!tel;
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
    (replay.arm ? showArmReplayAt : showReplayAt)(Math.max(c.t[0], replay.t));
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


// ── SO-101 arm: kinematic model (scenarios/so101_kin.py), scene, replay ─────
// Joint frames from NVIDIA's so101_new_calib.usd: [pos0 in parent, rot0 (w, x, y, z)]; child = parent·T(pos0)·R(rot0)·Rz(q).
const SO101_JOINTS = [
  [[0.0207909, -0.0230745, 0.0948817], [9e-07, -0.7071055, -0.7071081, 9e-07]],
  [[-0.0303992, -0.0182778, -0.0542], [0.4999982, -0.5, -0.5, -0.5000018]],
  [[-0.11257, -0.028, 0.0], [0.7071055, 0, 0, 0.7071081]],
  [[-0.1349, 0.0052, 0.0], [0.7071055, 0, 0, -0.7071081]],
  [[0.0, -0.0611, 0.0181], [9e-07, 9e-07, 0.7071081, 0.7071055]],
  [[0.0202, 0.0188, -0.0234], [0.7071055, 0.7071081, 0, 0]],
];
const SO101_HOME = [0.137, -0.3703, 0.4467, 1.4943, 0.137, 0.61];  // start pose (rad), gripper open 35°
const W2D = new THREE.Matrix4().makeRotationZ(Math.PI / 2);   // simulator world (arm faces -y) -> display (x forward)
function so101Points(q) {
  let T = new THREE.Matrix4();
  const pts = [new THREE.Vector3(0, 0, 0)], mats = [];
  SO101_JOINTS.forEach(([p, r], i) => {
    const F = new THREE.Matrix4().compose(new THREE.Vector3(...p), new THREE.Quaternion(r[1], r[2], r[3], r[0]), new THREE.Vector3(1, 1, 1));
    T = T.clone().multiply(F).multiply(new THREE.Matrix4().makeRotationZ(q[i] || 0));
    mats.push(T); pts.push(new THREE.Vector3().setFromMatrixPosition(T));
  });
  const g = mats[4], jaw = mats[5];
  const at = (M, v) => new THREE.Vector3(...v).applyMatrix4(M).applyMatrix4(W2D);
  return { chain: pts.slice(0, 6).map((v) => v.applyMatrix4(W2D)), site: at(g, [0, 0, -0.088]), fixedTip: at(g, [-0.0113, 0, -0.0988]),
           fixedBase: at(g, [-0.0113, 0, -0.06]), jawTip: at(jaw, [-0.0089, -0.077, 0.019]), jawBase: at(jaw, [0, 0, 0]) };
}
const armGroup = new THREE.Group(); scene.add(armGroup); armGroup.visible = false;
const armMat = new THREE.MeshStandardMaterial({ color: 0xb4bbc8, metalness: 0.3, roughness: 0.45 });
const armLinks = [], armJoints = [];
for (let i = 0; i < 7; i++) { const m = new THREE.Mesh(new THREE.CylinderGeometry(0.009, 0.009, 1, 10), armMat); armGroup.add(m); armLinks.push(m); }
for (let i = 0; i < 6; i++) { const m = new THREE.Mesh(new THREE.SphereGeometry(0.013, 12, 8), armMat); armGroup.add(m); armJoints.push(m); }
const armSite = new THREE.Mesh(new THREE.SphereGeometry(0.005), new THREE.MeshBasicMaterial({ color: 0xf2bf33 })); armGroup.add(armSite);
const armBase = new THREE.Mesh(new THREE.CylinderGeometry(0.045, 0.05, 0.03, 24), new THREE.MeshStandardMaterial({ color: 0x3a3f48 }));
armBase.rotation.x = Math.PI / 2; armBase.position.z = 0.015; armGroup.add(armBase);
let armScene = new THREE.Group(); armGroup.add(armScene);
let armCube = null;
function stick(m, a, b) {
  const d = new THREE.Vector3().subVectors(b, a), len = Math.max(d.length(), 1e-4);
  m.position.copy(a).addScaledVector(d, 0.5); m.scale.set(1, len, 1);
  m.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), d.normalize());
}
function poseArm(q) {
  const P = so101Points(q), c = P.chain;
  for (let i = 0; i < 5; i++) stick(armLinks[i], c[i], c[i + 1]);
  stick(armLinks[5], P.fixedBase, P.fixedTip); stick(armLinks[6], P.jawBase, P.jawTip);
  c.forEach((v, i) => armJoints[i].position.copy(v));
  armSite.position.copy(P.site);
}
const toDisplay = (wx, wy) => [-wy, wx];  // simulator world -> robot/display frame
function drawArmScene(sp) {
  armGroup.remove(armScene); armScene = new THREE.Group(); armGroup.add(armScene);
  const table = new THREE.Mesh(new THREE.PlaneGeometry(0.9, 0.9), new THREE.MeshStandardMaterial({ color: 0x1b222b, roughness: 0.9 }));
  table.position.set(0.15, 0, -0.0005); armScene.add(table);
  const g = new THREE.GridHelper(0.9, 18, 0x2f3a48, 0x232c37); g.rotation.x = Math.PI / 2; g.position.set(0.15, 0, 0); armScene.add(g);
  const t = sp.target, cu = sp.cube;
  const ring = new THREE.Mesh(new THREE.RingGeometry(t.tolerance_m * 0.85, t.tolerance_m, 40), new THREE.MeshBasicMaterial({ color: 0x39d98a, side: THREE.DoubleSide }));
  ring.position.set(t.x_m, t.y_m, t.platform_height_m + 0.001); armScene.add(ring);
  if (t.platform_height_m > 0) {
    const b = new THREE.Mesh(new THREE.BoxGeometry(0.07, 0.07, t.platform_height_m), new THREE.MeshStandardMaterial({ color: 0x73829a }));
    b.position.set(t.x_m, t.y_m, t.platform_height_m / 2); armScene.add(b);
  }
  armCube = new THREE.Mesh(new THREE.BoxGeometry(cu.size_m, cu.size_m, cu.size_m), new THREE.MeshStandardMaterial({ color: 0xd9573f, roughness: 0.6 }));
  armCube.add(new THREE.LineSegments(new THREE.EdgesGeometry(armCube.geometry), new THREE.LineBasicMaterial({ color: 0x000000, transparent: true, opacity: 0.4 })));
  armCube.position.set(cu.x_m, cu.y_m, cu.size_m / 2); armCube.rotation.z = THREE.MathUtils.degToRad(cu.yaw_deg); armScene.add(armCube);
  poseArm(SO101_HOME);
}
function prepareArmReplay(tel) {
  replay.arm = !!tel; replay.tel = tel; replay.t = 0; replay.playing = !!tel;
  $("#playback").classList.toggle("hidden", !tel);
  if (!tel) { poseArm(SO101_HOME); return; }
  const c = tel.columns; $("#scrub").max = c.t[c.t.length - 1]; $("#scrub").step = 0.02; $("#btn-play").textContent = "❚❚";
}
function showArmReplayAt(t) {
  const c = replay.tel.columns, n = c.t.length;
  const i = Math.min(n - 1, Math.max(0, Math.round((t - c.t[0]) / (c.t[1] - c.t[0]))));
  const q = replay.tel.joints?.position?.[i];
  if (q) poseArm(q);
  if (armCube) {
    const [x, y] = toDisplay(c.cube_x[i], c.cube_y[i]);
    armCube.position.set(x, y, c.cube_z[i]); armCube.rotation.z = THREE.MathUtils.degToRad(c.cube_yaw_deg[i] + 90);
  }
  $("#scrub").value = t;
  $("#scrub-label").textContent = `${t.toFixed(2)} s · ${c.phase[i]} · cube ${(c.cube_height[i] * 100).toFixed(1)} cm up · ${c.held[i] ? "in gripper" : "free"}`;
}
function armCharts(tel, rec, win) {
  const c = tel.columns, idx = win ? sliceWin(c, win) : c.t.map((_, i) => i), pick = (a) => idx.map((i) => a[i]);
  if (idx.length < 2) return [];
  const t = pick(c.t), ev = rec.results?.events || [], drop = ev.find((e) => e.type === "drop"), mark = drop ? drop.t : null;
  const cm = (a) => pick(a).map((v) => v * 100);
  const out = [
    chart("cube height above support (cm)", t, [{ name: "cube", y: cm(c.cube_height), color: "#d9573f" }], { markX: mark }),
    chart("cube ↔ grasp site distance (cm)", t, [{ name: "distance", y: cm(c.cube_site_dist), color: "#f2bf33" }], { thresholds: [{ y: 2, color: "#ff4d6d" }], markX: mark }),
    chart("gripper angle (°)", t, [{ name: "measured", y: pick(c.gripper_deg), color: "#5b9dff" }, { name: "commanded", y: pick(c.gripper_cmd_deg), color: "#8b98a8", dash: true }],
      { thresholds: rec.results?.gripper?.contact_deg !== undefined ? [{ y: rec.results.gripper.contact_deg, color: "#39d98a" }] : [], markX: mark }),
    chart("gripper torque (N·m)", t, [{ name: "effort", y: pick(c.gripper_effort), color: "#b48cff" }], { markX: mark }),
    chart("cube distance to target (cm)", t, [{ name: "xy distance", y: cm(c.target_dist_xy), color: "#39d98a" }], { thresholds: [{ y: rec.spec.target.tolerance_m * 100, color: "#39d98a" }], markX: mark }),
    chart("grasp site error (cm)", t, [{ name: "tracking", y: cm(c.site_err), color: "#5b9dff" }, { name: "model mismatch", y: cm(c.fk_err), color: "#d98c40", dash: true }], { markX: mark }),
  ];
  const v = tel.joints?.velocity;
  if (v) out.push(chart("peak joint speed (rad/s)", t, [{ name: "max |q̇| arm", y: idx.map((i) => Math.max(...v[i].slice(0, 5).map(Math.abs))), color: "#8b98a8" }], { markX: mark }));
  return out;
}
function drawArmCharts(tel, rec) { $("#charts").replaceChildren(...armCharts(tel, rec, null)); }

// ── Spec editor ────────────────────────────────────────────────────────────
const defOf = (name) => (name === "EnvironmentSpec" || name === "ArmTaskSpec" ? schema : schema.$defs[name]);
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

function renderArmEditor() {
  $("#spec-name").value = spec.name || "";
  $("#spec-desc").textContent = spec.description || "";
  const changed = () => { syncJson(); validateSoon(); };
  $("#arm-globals").replaceChildren(field("Table", spec.table, "friction", changed), field("ArmTaskSpec", spec, "duration_s", changed));
  $("#arm-cube").replaceChildren(...["size_m", "mass_kg", "friction", "x_m", "y_m", "yaw_deg"].map((k) => field("Cube", spec.cube, k, changed)));
  $("#arm-target").replaceChildren(...["x_m", "y_m", "tolerance_m", "platform_height_m"].map((k) => field("Target", spec.target, k, changed)));
  syncJson();
}
function renderEditor() {
  if (robotKind === "so101") return renderArmEditor();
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
    const out = await api("/api/validate", { method: "POST", body: { spec, robot: robotKind } });
    derived = out.derived;
    $("#spec-errors").classList.add("hidden");
    if (robotKind === "so101") {
      $("#spec-hash").textContent = `spec ${derived.spec_hash} · carry ${(derived.transport_distance_m * 100).toFixed(0)} cm`;
      $("#spec-warnings").replaceChildren();
      $("#btn-run").disabled = false;
      if (!viewingRun || viewingRun.spec_hash !== derived.spec_hash) { prepareArmReplay(null); drawArmScene(spec); }
      return;
    }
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
    const out = await api("/api/generate", { method: "POST", body: { prompt, current: modify ? spec : null, robot: robotKind } });
    const tries = out.attempts.length;
    setSpec(out.spec, { prompt: modify && lastPrompt ? `${lastPrompt}\n→ ${prompt}` : prompt, generation: { model: out.model, attempts: tries }, parent: modify ? parentRun : null });
    $("#gen-status").textContent = `✓ ${out.model}${tries > 1 ? ` (repaired after ${tries - 1} invalid draft${tries > 2 ? "s" : ""})` : ""}${(out.notes || []).length ? " · " + out.notes.join("; ") : ""}`;
  } catch (e) {
    $("#gen-status").textContent = "✕ " + e.message;
  } finally { btns.forEach((b) => (b.disabled = false)); }
}

// ── Policies ──────────────────────────────────────────────────────────────
let policyList = [];
async function loadPolicies(select) {
  policyList = await api("/api/policies");
  const sel = $("#policy-select"), keep = select || sel.value || localStorage.getItem("policy") || "builtin";
  sel.replaceChildren(...policyList.map((p) => el("option", { value: p.id }, p.id === "builtin" ? p.name : `${p.name} · ${p.id}`)));
  sel.value = policyList.some((p) => p.id === keep) ? keep : "builtin";
  const b = policyList.find((p) => p.id === "builtin");
  $("#policy-downloads").replaceChildren(...Object.entries(b.download).map(([f, u]) => el("a", { href: u, class: "mono" }, f)));
  showPolicyInfo();
}
function showPolicyInfo() {
  const p = policyList.find((x) => x.id === $("#policy-select").value);
  localStorage.setItem("policy", p?.id || "builtin");
  $("#policy-info").textContent = !p || p.id === "builtin" ? "physx/newton policy chosen by engine" :
    `${(p.files["policy.pt"].bytes / 1024).toFixed(0)} KB · ${p.env.policy_hz} Hz policy · uploaded ${p.uploaded_at.slice(0, 16).replace("T", " ")}`;
}
$("#policy-select").onchange = showPolicyInfo;
$("#btn-upload-policy").onclick = async () => {
  const f = $("#policy-file").files[0], e = $("#policy-env").files[0];
  if (!f || !e) { $("#policy-status").textContent = "choose both files"; return; }
  const fd = new FormData(); fd.append("policy", f); fd.append("env", e); fd.append("name", $("#policy-name").value.trim());
  $("#policy-status").textContent = "uploading…";
  try {
    const r = await fetch("/api/policies", { method: "POST", body: fd });
    const d = await r.json().catch(() => ({}));
    if (!r.ok) throw new Error(d.detail || r.statusText);
    $("#policy-status").textContent = `✓ uploaded ${d.name} (${d.id}); selected for the next run`;
    $("#policy-file").value = ""; $("#policy-env").value = ""; $("#policy-name").value = "";
    await loadPolicies(d.id);
  } catch (err) { $("#policy-status").textContent = "✕ " + err.message; }
};
loadPolicies().catch((e) => console.warn("policies", e));

// ── Runs ──────────────────────────────────────────────────────────────────
async function startRun() {
  $("#btn-run").disabled = true;
  try {
    const rec = await api("/api/runs", { method: "POST", body: { spec, prompt: lastPrompt, parent_run_id: parentRun, generation: lastGeneration, robot: robotKind,
      policy_id: robotKind === "go2" ? ($("#policy-select").value || "builtin") : null } });
    showRun(rec.run_id); refreshHistory();
  } catch (e) { alert(e.message); } finally { $("#btn-run").disabled = false; }
}

const fmt = (v, d = 2) => (v === null || v === undefined ? "—" : typeof v === "number" ? v.toFixed(d) : String(v));
window.showRun = (runId) => showRun(runId);  // used by shrink.js
async function showRun(runId) {
  clearTimeout(pollTimer);
  const rec = await api(`/api/runs/${runId}`);
  viewingRun = rec;
  const isArm = rec.robot_kind === "so101";
  if ((isArm ? "so101" : "go2") !== robotKind) await switchRobot(isArm ? "so101" : "go2", { spec: rec.spec, keepRun: true });
  document.dispatchEvent(new CustomEvent("run-shown", { detail: rec }));  // shrink.js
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
    const why = isArm ? (r.success ? `placed ${fmt((r.final_target_dist_m || 0) * 100, 1)} cm from the target` : `${(r.failure_kind || "failed").replace(/_/g, " ")} · cube ended ${fmt((r.final_target_dist_m || 0) * 100, 1)} cm from the target`) : r.fell ? `fell at x=${fmt(r.fall?.x)} m after ${fmt(r.fall?.walk_t, 1)} s (${r.fall?.reason})` : r.reached_goal ? `reached x=${fmt(r.goal_x_m)} m in ${fmt(r.goal_time_s, 1)} s` : `stopped at x=${fmt(r.max_x_m)} m`;
    v.replaceChildren(pass ? "PASS" : (rec.verdict || "").toUpperCase(), el("small", {}, `${rec.spec.name} · ${why}`));
  }
  $("#run-log").replaceChildren(...(rec.log || []).map((l) => el("div", {}, `${l.t.slice(11, 19)}  ${l.msg}`)));
  $("#run-log").scrollTop = 1e9;
  $("#checks").replaceChildren(...(rec.checks || []).map((c) => el("div", { class: `check ${c.passed ? "ok" : "no"}` },
    el("span", { class: "mark" }, c.passed ? "✓" : "✕"), el("div", {}, el("div", {}, c.criterion), el("div", { class: "detail" }, c.detail || "")))));
  const r = rec.results || {};
  const metrics = done && rec.status === "completed" ? (isArm ? [
    ["result", r.success ? "placed" : (r.failure_kind || "—").replace(/_/g, " "), ""], ["to target", fmt((r.final_target_dist_m ?? NaN) * 100, 1), "cm"],
    ["max lift", fmt((r.max_cube_height_m ?? NaN) * 100, 1), "cm"], ["max slip", fmt((r.max_slip_m ?? NaN) * 100, 1), "cm"],
    ["drops", fmt(r.drops, 0), ""], ["pushed before grasp", fmt((r.pushed_before_close_m ?? NaN) * 100, 1), "cm"],
    ["final tilt", fmt(r.final_tilt_deg, 0), "°"], ["duration", fmt(r.duration_s, 1), "s"]] : [
    ["progress x", fmt(r.progress_x_m), "m"], ["path length", fmt(r.path_m), "m"], ["mean speed", fmt(r.mean_speed_mps), "m/s"],
    ["max tilt", fmt(r.max_tilt_deg, 1), "°"], ["min clearance", fmt(r.min_clearance_m, 3), "m"], ["goal", fmt(r.goal_x_m), "m"],
    ["time to goal", fmt(r.goal_time_s, 1), "s"], ["yaw turned", fmt(r.total_yaw_deg, 0), "°"]]) : [];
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
  let tel = null;
  if (isArm) {
    if (art["telemetry.json"]) tel = await fetch(url("telemetry.json")).then((x) => x.json());
    drawArmScene(rec.spec); prepareArmReplay(tel); if (tel) drawArmCharts(tel, rec);
  } else {
    drawEnvironment(rec.derived_primitives, rec.derived?.goal_x);
    if (art["telemetry.json"]) {
      tel = await fetch(url("telemetry.json")).then((x) => x.json());
      drawRun(tel, r.fall); drawCharts(tel, rec);
    } else drawRun(null);
  }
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
  if (rec.robot_kind === "so101") return armCharts(tel, rec, win);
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
    el("div", { class: "cmp-head" }, el("span", {}, `original ${pair[0]} · controller ${ctlTxt(cmp.original.controller)}${cmp.same_policy ? "" : " · policy " + cmp.original.policy.name}`), el("span", {}, `improved ${pair[1]} · controller ${ctlTxt(cmp.improved.controller)}${cmp.same_policy ? "" : " · policy " + cmp.improved.policy.name}`)),
    cmp.same_policy ? "" : el("div", { class: "warnings" }, el("div", {}, "⚠ the two runs used different policies")),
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
  const drawWin = (w) => { $("#dbg-window").textContent = rec.robot_kind === "so101" ? `sim time ${w.t_from.toFixed(1)}–${w.t_to.toFixed(1)} s` : `sim time ${w.t_from.toFixed(1)}–${w.t_to.toFixed(1)} s (walk ${(w.t_from - (tel.settle_s || 1.5)).toFixed(1)}–${(w.t_to - (tel.settle_s || 1.5)).toFixed(1)} s)`; $("#dbg-charts").replaceChildren(...evidenceCharts(tel, rec, an, w)); };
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
      el("div", {}, el("div", { class: "name" }, el("span", { class: "robot-tag" }, r.robot_kind === "so101" ? "SO-101" : "Go2"), r.name || "(unnamed)"), el("div", { class: "sub" }, `${r.created_at.replace("T", " ").slice(0, 19)} · ${r.run_id}${r.parent_run_id ? " · from " + r.parent_run_id : ""}${r.controller && r.controller !== "none" ? " · controller: " + r.controller : ""}${r.policy ? " · policy: " + r.policy : ""}${r.alloy === "uploaded" ? " · in Alloy" : ""}`)),
      el("span", { class: `badge ${badge}` }, badge + (r.fell ? " · fell" : "") + (r.failure_kind ? " · " + r.failure_kind.replace(/_/g, " ") : "")));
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

async function switchRobot(kind, { spec: withSpec = null, keepRun = false } = {}) {
  robotKind = kind; localStorage.setItem("robot", kind); document.body.dataset.robot = kind;
  document.querySelectorAll(".robot-switch button").forEach((b) => b.classList.toggle("on", b.dataset.robot === kind));
  schema = await api(`/api/schema?robot=${kind}`);
  const presets = await api(`/api/presets?robot=${kind}`);
  const ex = kind === "so101" ? EXAMPLES_ARM : EXAMPLES;
  $("#examples").replaceChildren(...ex.map((t) => el("span", { class: "chip", onclick: () => { $("#prompt").value = t; } }, t.length > 46 ? t.slice(0, 44) + "…" : t)));
  $("#presets").replaceChildren(el("span", { class: "muted small" }, "presets:"), ...Object.entries(presets).map(([k, s]) => el("span", { class: "chip preset", onclick: () => setSpec(s, { prompt: null }) }, k)));
  $("#prompt").placeholder = kind === "so101" ? "e.g. Pick up a slippery 2 cm plastic cube and put it on a 4 cm block to the left" : "e.g. A wet loading ramp at 14 degrees, then a strip of broken pavement with a loose crate in the way";
  robot.visible = kind === "go2"; armGroup.visible = kind === "so101"; envGroup.visible = runGroup.visible = kind === "go2";
  grid.visible = floor.visible = kind === "go2";
  if (!keepRun) { viewingRun = null; replay.tel = null; $("#playback").classList.add("hidden"); }
  const want = new URLSearchParams(location.search).get("preset");
  setSpec(withSpec || presets[want] || presets[kind === "so101" ? "standard" : "flat"]);
  if (kind === "so101") { controls.target.set(0.17, 0.0, 0.04); camera.position.set(0.62, -0.5, 0.42); framedEnd = null; }
  else { framedEnd = null; frame(derived?.course_end_x); }
}
document.querySelectorAll(".robot-switch button").forEach((b) => (b.onclick = () => { if (b.dataset.robot !== robotKind) switchRobot(b.dataset.robot); }));

(async function init() {
  await switchRobot(robotKind);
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
