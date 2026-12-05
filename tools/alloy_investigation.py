"""Hand a run to an Alloy-connected AI tool and bring its investigation back into Terrain Trials.

Alloy's investigation agent is reachable only through its MCP server (https://aus.usealloy.ai/mcp),
which signs a person in through the browser; the web app cannot call it. A tool that is signed in
(Claude Code after `claude mcp add alloy --transport http https://aus.usealloy.ai/mcp`, Codex,
Cursor) can:

    uv run python tools/alloy_investigation.py brief  RUN_ID                 # print the investigation brief
    uv run python tools/alloy_investigation.py post   RUN_ID answer.md [--report-url URL]

`post` sends the answer to the running web app (POST /api/runs/RUN_ID/alloy/investigation), which
imports its JSON block (failure time, causes, evidence, controller changes, experiments, report link)
into the Alloy debugging panel.
"""

from __future__ import annotations

import argparse
import json
import sys
import urllib.error
import urllib.request


def _call(server: str, method: str, path: str, body: dict | None = None) -> dict:
    req = urllib.request.Request(server.rstrip("/") + path, method=method, headers={"content-type": "application/json"},
                                 data=json.dumps(body).encode() if body is not None else None)
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            return json.loads(r.read())
    except urllib.error.HTTPError as exc:
        sys.exit(f"{method} {path} failed: {exc.code} {exc.read().decode()[:500]}")
    except urllib.error.URLError as exc:
        sys.exit(f"cannot reach the web app at {server} ({exc.reason}); start it with: uv run uvicorn app.server:app --port 8765")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["brief", "post"])
    ap.add_argument("run_id")
    ap.add_argument("answer", nargs="?", help="file with Alloy's answer (post); '-' reads stdin")
    ap.add_argument("--report-url", default=None)
    ap.add_argument("--source", default="alloy via MCP client")
    ap.add_argument("--server", default="http://127.0.0.1:8765")
    a = ap.parse_args()
    if a.command == "brief":
        out = _call(a.server, "GET", f"/api/runs/{a.run_id}/alloy/brief")
        print(out["brief"])
        return
    if not a.answer:
        sys.exit("post needs the answer file (or '-' for stdin)")
    text = sys.stdin.read() if a.answer == "-" else open(a.answer).read()
    out = _call(a.server, "POST", f"/api/runs/{a.run_id}/alloy/investigation",
                {"text": text, "report_url": a.report_url, "source": a.source})
    print(json.dumps({"saved": True, "parsed": out.get("parsed") is not None, "report_url": out.get("report_url")}, indent=2))


if __name__ == "__main__":
    main()
