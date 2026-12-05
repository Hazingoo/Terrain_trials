# Terrain Trials

Describe a challenging place in plain English. An LLM turns it into a validated JSON environment
spec, Antioch builds it in Isaac Sim on a remote GPU, and Isaac Sim's **pretrained Unitree Go2
locomotion policy** walks through it. You get a pass/fail verdict, a video, 50 Hz telemetry and a
structured run record. Then you can edit the environment and rerun the same robot.

```
prompt ──OpenAI──▶ EnvironmentSpec JSON ──pydantic──▶ validated spec ──antioch.Client──▶ terrain_trial (Isaac Sim, remote)
   ▲                  (repair loop on errors)            │ 3D preview                       │ Go2FlatTerrainPolicy (unmodified)
   └──────── edit fields / "modify current" ◀────────────┘                                  ▼
                                               runs/<id>/run.json + artifacts ◀── checks, results, telemetry.json, video.mp4
```

## Layout

| Path | What it is |
|---|---|
| `scenarios/reference_walk.py` | An **unchanged copy** of `antioch-examples/isaac-sim-6.0.1/unitree/walk.py`. This is the baseline. |
| `scenarios/terrain_spec.py` | The spec: pydantic models for ramps, stairs, boxes (static or loose), friction patches and rough ground, plus the velocity command and success criteria. It also produces deterministic geometry (oriented boxes) and the terrain-height function. The same file runs locally (validation, preview) and remotely (building the world, fall check). |
| `scenarios/terrain_trial.py` | The Antioch scenarios `terrain_trial` (Newton) and `terrain_trial_physx` (PhysX, used by the app). The robot, policy and control loop are copied exactly from `walk.py`. They add the spec's colliders and physics materials, a command schedule, telemetry, fall detection, checks, an MP4 and snapshots. Every preset is a case. |
| `scenarios/controller.py` | Optional command-level controller between the command schedule and the unchanged policy: heading hold, lateral line hold, speed scale, tilt slowdown. The default is the identity. |
| `scenarios/telemetry_mcap.py` | Telemetry → MCAP (JSON messages with JSON Schemas). Runs on Antioch, and locally as a fallback. |
| `app/analysis.py` | Deterministic failure analysis from the recorded telemetry: when, causes with evidence windows, controller recommendations, follow-up experiments, and comparison metrics. |
| `app/alloy.py` | Alloy: stages `telemetry.mcap` + `run_metadata.json`, uploads them with `alloy-sdk`, builds the investigation brief, imports Alloy's answer. |
| `tools/alloy_investigation.py` | For an AI tool signed in to Alloy's MCP: print a run's brief, post the investigation back to the app. |
| `app/llm.py` | OpenAI call: JSON mode, with the spec's JSON Schema in the prompt. The answer is validated with pydantic, and up to 2 repair rounds feed the validation errors back to the model. |
| `app/runner.py` | Submits through `antioch.Client().scenario.run(...)`, follows the run, downloads its artifacts, and writes `runs/<id>/run.json` plus a line in `runs/index.jsonl`. |
| `app/server.py`, `app/static/` | FastAPI and a no-build web UI (three.js is vendored). |
| `tools/extract_go1_preview.py` | Builds `app/static/assets/go1_preview.json` from Go1 meshes (MuJoCo Menagerie) and a recorded gait. It is used only in the web preview; the robot simulated on Antioch is the Go2. |
| `tests/` | Checks that the colliders and the terrain-height function agree, plus validation rules. |

## Setup

```bash
cd terrain-trials
uv sync
uv run antioch auth login              # browser sign-in, first time only
cp .env.example .env                   # then set OPENAI_API_KEY, and ALLOY_API_KEY + ALLOY_DATA_URL for uploads
```

The SDK is `antioch-sim` 0.6.x. The examples' `uv.lock` pins 0.3.44, but `walk.py` itself uses
`antioch.SimulationConfig(...)` and `config=`, which only exist from 0.4 on. In 0.6 they are kept
"so released code runs unchanged". The 0.6 CLI uses `antioch scenario run NAME --set k=v` and has
sessions instead of `antioch run` / `machine`.

## Physics engine: PhysX for app runs

`walk.py` runs on Newton, so `terrain_trial` is kept on Newton for comparison with it. The web
app submits `terrain_trial_physx` instead, because Newton in `antioch-engine/isaac-sim-6.0.1`
ignores the friction you set on a surface. Newton's MuJoCo solver takes the *maximum* friction of
the two surfaces in contact. Setting `mjc:priority`, or switching to all-purpose material bindings,
did not make low friction take effect. Here are the runs that show it, on a 4 m wide 12° ramp:

| Run | Engine | μ | Result |
|---|---|---|---|
| `0c6a8854` | Newton | 1.0 | climbs to x = 3.04 m |
| `55a73d7c`, `1aeacef3` | Newton | 0.05 | climbs to x = 3.36 m and stands on the slope (should be impossible) |
| `ff1f8b59` | PhysX | 1.0 | climbs to x = 3.76 m |
| `2143d48b` | PhysX | 0.05 | slides back down, ending about 5 m away |

**Thin blocks.** Every static block extends 0.3 m below the floor. A 4 mm slab stalled the robot at
its edge at μ 1.0 exactly as it did at μ 0.05 (runs `97610e04`, `c979db80`), because the solver
was trapping the feet in a box thinner than their contact depth.

## Development order (how to verify each layer)

```bash
# 1. The original Go2 example, unchanged
uv run antioch scenario run unitree_walk --cases forward

# 2. Terrain physics: flat control, ice, ramp, obstacles, stairs, rough ground
uv run antioch suite run physics                       # every preset on PhysX (the app's engine)
uv run antioch suite run physics-newton                # the same on Newton, for comparison
uv run antioch scenario list --scenario terrain_trial --json      # compare progress / falls / tilt
uv run antioch scenario download SCENARIO_RUN_ID                   # video.mp4, telemetry.json, PNGs

# 3 + 4. The app (generation + UI)
uv run uvicorn app.server:app --port 8000      # open http://localhost:8000
uv run pytest -q
```

## Spec (v1.0)

Frame: the robot starts at the origin facing +x, and +y is its left. Units are metres, degrees and
seconds. The full JSON Schema is served at `/api/schema`.

```json
{
  "schema_version": "1.0", "name": "porch steps", "description": "...",
  "ground": {"friction": 1.0, "restitution": 0.0},
  "features": [
    {"kind": "stairs", "start_x": 1.5, "step_count": 3, "step_height_m": 0.08, "step_depth_m": 0.3,
     "width_m": 2.0, "top_length_m": 1.2, "descend": true, "center_y": 0.0, "friction": null},
    {"kind": "ramp", "start_x": 6, "angle_deg": 12, "length_m": 2, "top_length_m": 1, "descend": true},
    {"kind": "friction_patch", "start_x": 1, "length_m": 3, "width_m": 2.5, "friction": 0.06, "label": "ice"},
    {"kind": "rough", "start_x": 9, "length_m": 3, "max_height_m": 0.05, "cell_size_m": 0.25, "seed": 0},
    {"kind": "box", "x": 4, "y": 0.2, "size_x": 0.3, "size_y": 0.3, "size_z": 0.2, "dynamic": true, "mass_kg": 2}
  ],
  "command": {"vx": 1.0, "vy": 0.0, "wz": 0.0},
  "command_schedule": [{"t_s": 5, "vx": 0.5, "vy": 0, "wz": 0.6}],
  "duration_s": 10,
  "success": {"goal_x_m": null, "max_tilt_deg": 45, "min_clearance_m": 0.12}
}
```

**Verdict.** A run passes when the robot settles upright, does not fall, stays under
`max_tilt_deg`, and reaches the goal. The goal is `goal_x_m` if set, otherwise 0.3 m past the
last feature. A **fall** means tilt above `max_tilt_deg`, or base height above the terrain under
the feet below `min_clearance_m`, held for 0.3 s. After a fall the command goes to zero and the
run stops 1 s later.

**Known limitation.** `Go2FlatTerrainPolicy` is blind: it uses proprioception only and was trained
on flat ground. Steps and obstacles are deliberately out of its training distribution, so failures
on them are expected results, not bugs.

## Alloy debugging loop

Generate environment → run on Antioch → detect the failure → send telemetry to Alloy → investigate →
apply a controller change → rerun the identical environment → compare.

1. **Telemetry.** `terrain_trial` records at 50 Hz: base pose, linear and angular velocity, roll/pitch/yaw,
   tilt, clearance over the terrain under the feet, scheduled and sent command, controller errors, the 12
   joint positions/velocities/efforts, per-foot contact forces (PhysX contact sensors, when they report)
   and the surface (feature, part, friction) under the robot. It writes `telemetry.json` (schema v2) and
   `telemetry.mcap`, which the runner downloads with the other Antioch artifacts. If the engine image cannot
   load the `mcap` package, the app converts `telemetry.json` to MCAP locally.
2. **Upload.** When a run fails (or on request), `runs/<id>/alloy/` (`telemetry.mcap` + `run_metadata.json`)
   is uploaded with `alloy-sdk` to `uploads/sdk-uploads/terrain-trials/<run_id>/`. Every metadata key
   becomes a mission filter. Alloy's docs say new MCAP uploads become missions in organisations with Storage
   and the Agent Platform; they do not confirm this for SDK uploads.
3. **Investigation.** Alloy's agent is reachable through its MCP server (`https://aus.usealloy.ai/mcp`,
   Streamable HTTP + OAuth). The web app is its own MCP client (`app/alloy_mcp.py`, Python `mcp` SDK):
   **Connect Alloy** in the panel registers the app with Alloy's OAuth server and opens the sign-in page;
   Alloy redirects back to `/api/alloy/mcp/callback`. Tokens are kept in `runs/.alloy_mcp/oauth.json`
   (gitignored, mode 0600) and refreshed by the SDK. **Investigate with Alloy** sends the run's brief to
   the `alloy_request` tool (its argument is read from the tool's live input schema) and stores the reply
   with the run. The upload still uses the API key, because the MCP server has no upload tool. Without the
   connection, paste the brief into Alloy by hand and paste the answer back, or post it with
   `tools/alloy_investigation.py post RUN_ID answer.md`. The answer's JSON block (failure time, causes,
   evidence, controller changes, experiments, report link) is shown in the panel.
4. **Local analysis.** Next to Alloy's answer, the panel shows Terrain Trials' own analysis of the same
   telemetry, labelled as such, with plots zoomed to each evidence window.
5. **Retest and compare.** "Apply & rerun" submits the same spec with the chosen controller
   (`controller_json`) as a new Antioch run linked to the original. The panel then compares the two runs:
   fall, time to fall, course completion, furthest x, speed tracking, lateral offset, heading drift, tilt and
   clearance.

## Run records



`runs/<run_id>/run.json` (`"schema": "terrain-trials.run/v1"`) contains:

- the prompt, and the parent run if this run is an edit of an earlier one;
- the LLM model and how many attempts it took;
- the exact spec and its hash;
- the Antioch `scenario_run_id`, `invocation_id`, session, phase, outcome and timestamps;
- the checks, the results (fall event, progress, tilt, clearance and more), the artifact paths, and a status log.

`artifacts/telemetry.json` (`terrain-trials.telemetry/v2`) stores columns at 50 Hz:
`t, x, y, z, vx, vy, vz, speed, wx, wy, wz, roll_deg, pitch_deg, yaw_deg, tilt_deg, terrain_z, clearance,
cmd_vx, cmd_vy, cmd_wz` (sent to the policy), `sched_vx, sched_vy, sched_wz` (from the spec),
`heading_err, lateral_err, speed_scale, surface_feature, surface_kind, surface_part, surface_friction, phase`,
plus `joints` (names, position, velocity, effort per sample), `contacts` (when measured), events, checks, the
spec and the controller. Runs recorded before v2 lack the added columns; the analysis and the MCAP export
handle both. `run.json` also stores `controller`, `retest_of` and `alloy` (upload result, investigations). `runs/index.jsonl` holds one
summary line per finished run. Antioch keeps its own copy of each run, so you can always fetch it
again with `antioch scenario show/download <scenario_run_id>`.
