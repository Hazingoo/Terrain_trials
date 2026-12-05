// "Find the simplest failing scene": shrink a failed robot trial on Antioch.
// Self-contained: app.js announces the run it shows ("run-shown") and exposes window.showRun.

const $ = (s) => document.querySelector(s);
const el = (tag, attrs = {}, ...kids) => {
  const n = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (k === "class") n.className = v; else if (k.startsWith("on")) n.addEventListener(k.slice(2), v);
    else if (v !== undefined && v !== null && v !== false) n.setAttribute(k, v === true ? "" : v);
  }
  for (const c of kids.flat()) if (c !== null && c !== undefined && c !== false) n.append(c.nodeType ? c : document.createTextNode(c));
  return n;
};
async function api(path, opts) {
  const r = await fetch(path, opts);
  const body = await r.json().catch(() => ({}));
  if (!r.ok) throw new Error(typeof body.detail === "string" ? body.detail : JSON.stringify(body.detail || body));
  return body;
}
const post = (path, body = {}) => api(path, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });

const STATUS = {
  running: ["running", "pending"], done: ["simplest found", "ok"], budget_exhausted: ["budget spent", "warn"],
  cancelled: ["cancelled", "muted"], interrupted: ["interrupted", "warn"], error: ["error", "bad"],
};
const MODES = {
  fell: "fell", stalled: "didn't reach the goal", tilt: "tilted past the limit", unsettled: "never settled",
  unreachable: "couldn't reach a pose", missed_grasp: "missed the grasp", dropped: "dropped the cube",
  timeout: "timed out", tipped_over: "cube tipped over", off_target: "placed off target",
  not_resting: "cube didn't rest on the target", unknown: "failure mode unavailable",
};
const CAND = { "still fails": "bad", passed: "ok", "fails differently": "warn", error: "warn", abandoned: "muted" };

const card = el("div", { class: "card hidden", id: "shrink-card" });
$("#result-card").after(card);

let shown = null, jobId = null, timer = null;

document.addEventListener("run-shown", (e) => {
  const rec = e.detail;
  const same = shown && shown.run_id === rec.run_id && shown.status === rec.status;
  shown = rec;
  if (!same) refresh();
});

async function refresh() {
  clearTimeout(timer);
  jobId = null;
  const rec = shown;
  if (!rec || rec.status !== "completed") { card.classList.add("hidden"); return; }
  let jobs = [];
  try { jobs = await api(`/api/runs/${rec.run_id}/shrinks`); } catch (e) { console.warn("shrinks", e); }
  if (shown !== rec) return;
  const job = jobs.find((j) => j.active) || jobs[0];
  if (job) { jobId = job.job_id; render(job, rec); }
  else if (rec.verdict === "failed") { jobId = null; renderStart(rec); }
  else card.classList.add("hidden");
}

async function pollJob() {
  clearTimeout(timer);
  if (!jobId || !shown) return;
  const id = jobId, runId = shown.run_id;
  try {
    const job = await api(`/api/shrinks/${id}`);
    if (jobId === id && shown?.run_id === runId) render(job, shown);
  } catch (e) {
    if (jobId !== id || shown?.run_id !== runId) return;
    console.warn("shrink job", e);
    timer = setTimeout(pollJob, 5000);
  }
}

function header(extra) {
  return el("div", { class: "row between" }, el("h2", {}, "Simplest failing scene"), extra);
}

function startForm(rec, label = "Find simplest failing scene") {
  const budget = el("input", { type: "number", min: 1, max: 200, value: 24, class: "shrink-budget" });
  const same = el("input", { type: "checkbox", checked: true });
  const status = el("span", { class: "muted small" });
  const btn = el("button", { class: "primary", onclick: async () => {
    btn.disabled = true; status.textContent = "starting…";
    try {
      const job = await post(`/api/runs/${rec.run_id}/shrink`, { budget: Number(budget.value) || 24, same_mode: same.checked });
      if (shown?.run_id !== rec.run_id) return;
      jobId = job.job_id; render(job, rec);
    } catch (e) { status.textContent = e.message; btn.disabled = false; }
  } }, label);
  return el("div", { class: "shrink-form" },
    el("div", { class: "row" }, btn,
      el("label", { class: "small muted" }, "run budget ", budget),
      el("label", { class: "small muted shrink-check" }, same, " same failure mode only"), status));
}

function renderStart(rec) {
  const isArm = (rec.robot_kind || rec.spec?.robot) === "so101";
  const changes = isArm
    ? "adjust cube size, mass, grip, or placement, or lower the platform"
    : "drop a feature, soften a ramp, lower a step, or restore grip";
  card.classList.remove("hidden");
  card.replaceChildren(header(null),
    el("p", { class: "muted small" },
      `Tries one change at a time (${changes}) and keeps the simplest scene that still fails.`),
    startForm(rec));
}

function render(job, rec) {
  card.classList.remove("hidden");
  const [label, cls] = STATUS[job.status] || [job.status, "muted"];
  const s = job.settings, steps = job.steps, top = steps[0].complexity || 1;
  const left = s.budget - job.evaluations;

  const ladder = el("ol", { class: "shrink-ladder" }, ...steps.map((st, i) => {
    const last = i === steps.length - 1;
    const here = st.run_id === rec.run_id;
    return el("li", { class: `${last ? "minimal" : ""} ${here ? "here" : ""}` },
      el("div", { class: "row between" },
        el("span", {}, i === 0 ? el("b", {}, "original") : st.change,
          last && i > 0 ? el("span", { class: `pill ${job.status === "done" ? "ok" : ""}` }, job.status === "done" ? "simplest" : "simplest so far") : null),
        el("a", { href: "#", class: "mono small", onclick: (e) => { e.preventDefault(); if (st.run_id) window.showRun(st.run_id); } }, st.run_id || "")),
      el("div", { class: "shrink-bar" }, el("i", { style: `width:${Math.max(2, (100 * st.complexity) / top).toFixed(1)}%` })),
      el("div", { class: "muted small" },
        `complexity ${st.complexity.toFixed(2)}`,
        st.features != null ? ` · ${st.features} feature${st.features === 1 ? "" : "s"}` : "",
        st.mode ? ` · ${MODES[st.mode] || st.mode}` : "",
        st.progress_x_m != null && st.goal_x_m != null ? ` · reached x=${st.progress_x_m.toFixed(2)} of ${st.goal_x_m.toFixed(2)} m` : "",
        st.final_target_dist_m != null && st.tolerance_m != null
          ? ` · ${(st.final_target_dist_m * 100).toFixed(1)} cm from target (${(st.tolerance_m * 100).toFixed(1)} cm tolerance)` : ""));
  }));

  const round = steps.length;
  const tried = job.candidates.filter((c) => c.round === round);
  const roundBox = tried.length && job.status === "running" ? el("div", {},
    el("h3", {}, `Trying now (round ${round})`),
    ...tried.map((c) => el("div", { class: "shrink-cand" },
      el("span", { class: `pill ${CAND[c.status] || "pending"}` }, c.status),
      el("span", {}, c.change),
      c.run_id ? el("a", { href: "#", class: "mono small", onclick: (e) => { e.preventDefault(); window.showRun(c.run_id); } }, c.run_id) : null))) : null;

  const rejected = job.candidates.filter((c) => c.round < round || job.status !== "running").filter((c) => c.status !== "still fails");
  const history = rejected.length ? el("details", {}, el("summary", { class: "small" }, `${rejected.length} simplifications that did not keep the failure`),
    ...rejected.map((c) => el("div", { class: "shrink-cand" },
      el("span", { class: `pill ${CAND[c.status] || ""}` }, c.status === "fails differently" ? `fails differently (${MODES[c.mode] || c.mode})` : c.status),
      el("span", { class: "small" }, `round ${c.round}: ${c.change}`),
      c.run_id ? el("a", { href: "#", class: "mono small", onclick: (e) => { e.preventDefault(); window.showRun(c.run_id); } }, c.run_id) : null))) : null;

  const actions = el("div", { class: "row" });
  if (job.active) actions.append(el("button", { class: "ghost small", onclick: async (e) => { e.target.disabled = true; try { await post(`/api/shrinks/${job.job_id}/cancel`); } catch (x) { alert(x.message); } pollJob(); } }, "Cancel"));
  if (!job.active && ["interrupted", "cancelled", "error"].includes(job.status) || (!job.active && job.status === "budget_exhausted" && left > 0))
    actions.append(el("button", { class: "ghost small", onclick: async (e) => { e.target.disabled = true; try { await post(`/api/shrinks/${job.job_id}/resume`); } catch (x) { alert(x.message); } pollJob(); } }, "Resume"));
  const minimal = steps[steps.length - 1];
  if (!job.active && rec.verdict === "failed" && minimal.run_id === rec.run_id && rec.run_id !== job.source_run_id && job.status !== "done")
    actions.append(startForm(rec, "Keep simplifying from here"));

  card.replaceChildren(...[
    header(el("span", { class: `pill ${cls}` }, label)),
    el("p", { class: "muted small" },
      `Job ${job.job_id} on run `, el("a", { href: "#", class: "mono", onclick: (e) => { e.preventDefault(); window.showRun(job.source_run_id); } }, job.source_run_id),
      ` · ${job.evaluations}/${s.budget} runs used`, job.errors ? ` · ${job.errors} errored` : "",
      job.target_mode ? ` · must keep failing the same way (${MODES[job.target_mode] || job.target_mode})` : " · any failure counts"),
    ladder, roundBox, history,
    job.error ? el("div", { class: "errors" }, job.error) : null,
    el("div", { class: "log mono small shrink-log" }, ...job.log.slice(-6).map((l) => el("div", {}, `${l.t.slice(11, 19)}  ${l.msg}`))),
    actions,
  ].filter(Boolean));
  if (job.active) timer = setTimeout(pollJob, 3000);
}
