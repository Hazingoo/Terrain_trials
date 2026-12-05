"""Uploaded Go2 locomotion policies.

A policy is the pair Isaac Sim's ``Go2FlatTerrainPolicy`` loads: a TorchScript file (``*.pt``) and the
Isaac Lab environment config it was trained with (``env.yaml``: decimation, sim dt, actuator gains,
default joint positions). The robot wrapper is unchanged, so an uploaded policy must use the same
interface as the built-in one: a 48-value observation (base linear/angular velocity, gravity, command,
joint position error, joint velocity, previous action) mapped to 12 joint position targets.

Uploads are stored by content hash in ``policies/<id>/`` at the project root. That folder is part of
the project source Antioch syncs to ``/workspace/project`` before every run (antioch.yaml ``sync``;
it must not be gitignored), so the scenario loads the files from there. Only the folder's id travels
as a run parameter.

Checks here are structural (no torch locally): the .pt must be a TorchScript archive, and the YAML must
carry the fields Isaac Sim's loader reads. The real load happens on Antioch; if it fails, the run fails
with the loader's error.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import io
import json
import re
import zipfile

import yaml

from app.paths import ROOT

POLICY_DIR = ROOT / "policies"
MAX_POLICY_BYTES = 64 * 1024 * 1024  # Antioch's per-file source limit
MAX_ENV_BYTES = 2 * 1024 * 1024
BUILTIN = {
    "id": "builtin",
    "name": "Isaac Sim Go2FlatTerrainPolicy (built-in)",
    "source": "Isaac Sim 6.0 assets: Isaac/Samples/Policies/go2/{physx,newton}_policy.pt + _env.yaml, chosen by the physics engine",
    "download": {
        "physx_policy.pt": "https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/6.0/Isaac/Samples/Policies/go2/physx_policy.pt",
        "physx_env.yaml": "https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/6.0/Isaac/Samples/Policies/go2/physx_env.yaml",
        "newton_policy.pt": "https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/6.0/Isaac/Samples/Policies/go2/newton_policy.pt",
        "newton_env.yaml": "https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/6.0/Isaac/Samples/Policies/go2/newton_env.yaml",
    },
}
BUILTIN_REF = {"id": "builtin", "name": BUILTIN["name"]}
_ID = re.compile(r"^[0-9a-f]{12}$")


class PolicyError(ValueError):
    pass


def _now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")


class _Loader(yaml.SafeLoader):
    """The same tolerance as Isaac Sim's parse_env_config: Python tuples kept, unknown tags ignored."""


_Loader.add_constructor("tag:yaml.org,2002:python/tuple", lambda l, n: tuple(l.construct_sequence(n)))
_Loader.add_constructor(None, lambda l, n: None)


def check_torchscript(data: bytes) -> dict:
    if len(data) > MAX_POLICY_BYTES:
        raise PolicyError(f"policy file is {len(data) >> 20} MiB; the limit is {MAX_POLICY_BYTES >> 20} MiB")
    try:
        names = zipfile.ZipFile(io.BytesIO(data)).namelist()
    except zipfile.BadZipFile:
        raise PolicyError("the policy is not a TorchScript archive (torch.jit.save output is a zip file); "
                          "export it with torch.jit.script/trace + torch.jit.save, e.g. Isaac Lab's exporter")
    if not any(n.endswith("/data.pkl") for n in names) or not any("/code/" in n for n in names):
        raise PolicyError("the archive has no TorchScript code/ and data.pkl: a plain state_dict or checkpoint cannot be "
                          "loaded with torch.jit.load; export the policy with torch.jit.save")
    return {"files_in_archive": len(names), "root": names[0].split("/")[0] if names else ""}


def check_env(data: bytes) -> dict:
    if len(data) > MAX_ENV_BYTES:
        raise PolicyError("env.yaml is over 2 MiB")
    try:
        cfg = yaml.load(io.BytesIO(data), Loader=_Loader)
    except yaml.YAMLError as exc:
        raise PolicyError(f"env.yaml does not parse: {exc}")
    if not isinstance(cfg, dict):
        raise PolicyError("env.yaml is not a mapping")
    missing = []

    def get(path):
        cur = cfg
        for k in path.split("."):
            if not isinstance(cur, dict) or k not in cur:
                missing.append(path)
                return None
            cur = cur[k]
        return cur

    decimation, sim_dt = get("decimation"), get("sim.dt")
    get("sim.render_interval")
    actuators = get("scene.robot.actuators")
    joint_pos = get("scene.robot.init_state.joint_pos")
    get("scene.robot.init_state.joint_vel")
    if missing:
        raise PolicyError("env.yaml lacks fields Isaac Sim's policy loader reads: " + ", ".join(missing) +
                          " (use the env.yaml Isaac Lab writes next to the exported policy, params/env.yaml)")
    if not isinstance(actuators, dict) or not actuators:
        raise PolicyError("env.yaml scene.robot.actuators is empty")
    for name, a in actuators.items():
        if not isinstance(a, dict) or "joint_names_expr" not in a:
            raise PolicyError(f"actuator {name!r} has no joint_names_expr")
    try:
        policy_hz = 1.0 / (float(sim_dt) * int(decimation))
    except (TypeError, ValueError, ZeroDivisionError):
        raise PolicyError("env.yaml decimation / sim.dt are not numbers")
    scale = (((cfg.get("actions") or {}).get("joint_pos") or {}).get("scale"))
    return {"decimation": int(decimation), "sim_dt": float(sim_dt), "policy_hz": round(policy_hz, 3),
            "actuators": list(actuators), "joint_pos_keys": list((joint_pos or {}).keys())[:16],
            "action_scale_in_yaml": scale}


def save(name: str, policy_bytes: bytes, env_bytes: bytes, policy_filename: str = "policy.pt", env_filename: str = "env.yaml",
         engine_hint: str | None = None, notes: str | None = None) -> dict:
    ts_info = check_torchscript(policy_bytes)
    env_info = check_env(env_bytes)
    h = hashlib.sha256()
    h.update(hashlib.sha256(policy_bytes).digest())
    h.update(hashlib.sha256(env_bytes).digest())
    pid = h.hexdigest()[:12]
    d = POLICY_DIR / pid
    d.mkdir(parents=True, exist_ok=True)
    (d / "policy.pt").write_bytes(policy_bytes)
    (d / "env.yaml").write_bytes(env_bytes)
    meta_path = d / "policy.json"
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    meta.update({
        "id": pid, "name": (name or "").strip()[:120] or policy_filename, "uploaded_at": meta.get("uploaded_at") or _now(),
        "files": {"policy.pt": {"from": policy_filename, "bytes": len(policy_bytes), "sha256": hashlib.sha256(policy_bytes).hexdigest()},
                  "env.yaml": {"from": env_filename, "bytes": len(env_bytes), "sha256": hashlib.sha256(env_bytes).hexdigest()}},
        "torchscript": ts_info, "env": env_info, "engine_hint": engine_hint, "notes": (notes or "")[:2000] or None,
        "path": f"policies/{pid}",
    })
    meta_path.write_text(json.dumps(meta, indent=2))
    return meta


def get(pid: str | None) -> dict:
    if not pid or pid == "builtin":
        return BUILTIN
    if not _ID.match(pid):
        raise PolicyError("bad policy id")
    p = POLICY_DIR / pid / "policy.json"
    if not p.exists():
        raise PolicyError(f"no uploaded policy {pid}")
    return json.loads(p.read_text())


def list_all() -> list[dict]:
    out = [BUILTIN]
    if POLICY_DIR.exists():
        metas = []
        for p in POLICY_DIR.glob("*/policy.json"):
            try:
                metas.append(json.loads(p.read_text()))
            except json.JSONDecodeError:
                continue
        out += sorted(metas, key=lambda m: m.get("uploaded_at", ""), reverse=True)
    return out


def delete(pid: str) -> None:
    get(pid)  # validates
    import shutil
    shutil.rmtree(POLICY_DIR / pid)


def run_param(pid: str | None) -> str | None:
    """The scenario parameter for a policy: None for the built-in one (runs keep their old parameters)."""
    if not pid or pid == "builtin":
        return None
    m = get(pid)
    return json.dumps({"id": m["id"], "path": m["path"], "sha256": {k: v["sha256"] for k, v in m["files"].items()}, "name": m["name"]},
                      separators=(",", ":"))


def label(pid: str | None) -> str:
    try:
        return get(pid)["name"]
    except PolicyError:
        return f"unknown policy {pid}"
