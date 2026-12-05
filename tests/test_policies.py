"""Uploaded policies: structural checks, content-addressed storage, scenario-side resolution."""

import io
import json
import sys
import zipfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scenarios"))
sys.path.insert(0, str(ROOT))
from app import policies  # noqa: E402

ENV = b"""decimation: 4
sim:
  dt: 0.005
  render_interval: 4
scene:
  robot:
    init_state:
      joint_pos: {.*L_hip_joint: 0.1, .*R_hip_joint: -0.1}
      joint_vel: {.*: 0.0}
    actuators:
      base_legs: {joint_names_expr: [.*], stiffness: 25.0, damping: 0.5}
    spawn:
      articulation_props: {enabled_self_collisions: false}
actions:
  joint_pos: {scale: 0.25}
"""


def _ts() -> bytes:
    b = io.BytesIO()
    with zipfile.ZipFile(b, "w") as z:
        z.writestr("policy/data.pkl", b"x")
        z.writestr("policy/code/__torch__/m.py", b"y")
    return b.getvalue()


@pytest.fixture
def store(tmp_path, monkeypatch):
    monkeypatch.setattr(policies, "POLICY_DIR", tmp_path / "policies")
    return tmp_path


def test_save_is_content_addressed_and_listed(store):
    a = policies.save("mine", _ts(), ENV, "export.pt", "env.yaml")
    assert a["path"] == f"policies/{a['id']}" and a["env"]["policy_hz"] == 50.0
    assert (store / "policies" / a["id"] / "policy.pt").read_bytes() == _ts()
    assert policies.save("again", _ts(), ENV)["id"] == a["id"]  # same bytes, same folder
    ids = [p["id"] for p in policies.list_all()]
    assert ids[0] == "builtin" and a["id"] in ids
    ref = json.loads(policies.run_param(a["id"]))
    assert ref["sha256"]["policy.pt"] == a["files"]["policy.pt"]["sha256"]
    assert policies.run_param("builtin") is None and policies.run_param(None) is None


def test_rejects_checkpoints_and_incomplete_env(store):
    with pytest.raises(policies.PolicyError, match="TorchScript"):
        policies.save("x", b"not a zip", ENV)
    b = io.BytesIO()
    with zipfile.ZipFile(b, "w") as z:
        z.writestr("archive/data.pkl", b"x")  # torch.save state_dict: no code/
    with pytest.raises(policies.PolicyError, match="code/"):
        policies.save("x", b.getvalue(), ENV)
    with pytest.raises(policies.PolicyError, match="scene.robot.actuators"):
        policies.save("x", _ts(), b"decimation: 4\nsim: {dt: 0.005, render_interval: 4}\n")
    with pytest.raises(policies.PolicyError):
        policies.get("../../etc")


def test_scenario_resolves_and_verifies_synced_files(store, monkeypatch):
    import terrain_trial as tt
    meta = policies.save("mine", _ts(), ENV)
    monkeypatch.setenv("ANTIOCH_PROJECT_DIR", str(store))
    got = tt._resolve_policy(policies.run_param(meta["id"]))
    assert got["policy_path"].endswith(f"policies/{meta['id']}/policy.pt")
    assert tt._resolve_policy("") is None
    (store / "policies" / meta["id"] / "env.yaml").write_bytes(ENV + b"# edited\n")
    with pytest.raises(ValueError, match="sha256"):
        tt._resolve_policy(policies.run_param(meta["id"]))
    with pytest.raises(ValueError, match="under policies/"):
        tt._resolve_policy(json.dumps({"path": "../secrets"}))
