"""The web app as its own client of Alloy's MCP server (Streamable HTTP + OAuth, no API key).

Flow: "Connect Alloy" in the panel -> the MCP SDK discovers Alloy's OAuth server and registers this app
(dynamic client registration) -> the panel opens Alloy's sign-in page -> Alloy redirects back to
``/api/alloy/mcp/callback`` -> the SDK exchanges the code for tokens, which are kept in
``runs/.alloy_mcp/oauth.json`` (gitignored, mode 0600) and refreshed by the SDK.

Tool parameters are not documented, so nothing here hard-codes them: the tool list and input schemas
are read from the server at connect time (``runs/.alloy_mcp/tools.json``) and the investigation request
is mapped onto the schema of the request tool (``ask_alloy`` unless ``ALLOY_MCP_REQUEST_TOOL`` says
otherwise). ``ask_alloy`` answers in the background: a reply with ``status: "working"`` lists the
conversations in ``waiting_on``, which ``ask_alloy_result`` is polled with until the answer arrives.
An action Alloy holds for approval (``needs_confirmation``) is shown to the person and only runs through
``confirm_alloy_action`` when they approve it. Whatever Alloy returns is stored verbatim with the run.
"""

from __future__ import annotations

import asyncio
import datetime as dt
import json
import os
import re
from contextlib import asynccontextmanager
from typing import Any

from app.paths import RUNS

SERVER_URL = os.environ.get("ALLOY_MCP_URL", "https://aus.usealloy.ai/mcp")
STATE_DIR = RUNS / ".alloy_mcp"
OAUTH_FILE = STATE_DIR / "oauth.json"
TOOLS_FILE = STATE_DIR / "tools.json"
AUTH_WAIT_S = 600
CALL_TIMEOUT_S = float(os.environ.get("ALLOY_MCP_TIMEOUT_S", "1200"))
POLL_TOOL, CONFIRM_TOOL, SHOW_TOOL = "ask_alloy_result", "confirm_alloy_action", "show_artifacts"
ANALYTICS = "a robotics simulation-testing app investigating a failed test run"
MAX_WAIT_S = float(os.environ.get("ALLOY_MCP_MAX_WAIT_S", "2400"))
# Names tried, in order, for the string argument that carries the request text.
_TEXT_KEYS = ("prompt", "request", "message", "query", "question", "task", "instructions", "input", "text", "content")


def _now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")


def request_tool_name() -> str:
    return os.environ.get("ALLOY_MCP_REQUEST_TOOL", "ask_alloy")


def _read(path) -> dict:
    try:
        return json.loads(path.read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return {}


def _write_private(path, data: dict) -> None:
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, default=str))
    os.chmod(tmp, 0o600)
    tmp.replace(path)


class FileTokenStorage:
    """``mcp.client.auth.TokenStorage`` backed by a private JSON file.

    The registered client is tied to its redirect URI; if the app is served from a different address
    the stored registration is dropped so the SDK registers again."""

    def __init__(self, redirect_uri: str):
        self.redirect_uri = redirect_uri

    async def get_tokens(self):
        from mcp.shared.auth import OAuthToken
        d = _read(OAUTH_FILE).get("tokens")
        return OAuthToken.model_validate(d) if d else None

    async def set_tokens(self, tokens) -> None:
        data = _read(OAUTH_FILE)
        data["tokens"] = tokens.model_dump(mode="json", exclude_none=True)
        data["tokens_saved_at"] = _now()
        _write_private(OAUTH_FILE, data)

    async def get_client_info(self):
        from mcp.shared.auth import OAuthClientInformationFull
        d = _read(OAUTH_FILE).get("client_info")
        if not d or self.redirect_uri not in [str(u) for u in d.get("redirect_uris") or []]:
            return None
        return OAuthClientInformationFull.model_validate(d)

    async def set_client_info(self, client_info) -> None:
        data = _read(OAUTH_FILE)
        data["client_info"] = client_info.model_dump(mode="json", exclude_none=True)
        _write_private(OAUTH_FILE, data)


class AlloyMCP:
    """One per server process. All methods run on the FastAPI event loop."""

    def __init__(self):
        self.state = "connected" if _read(OAUTH_FILE).get("tokens") else "disconnected"
        self.auth_url: str | None = None
        self.error: str | None = None
        self.redirect_uri: str | None = _read(OAUTH_FILE).get("redirect_uri")
        self._pending: asyncio.Future | None = None
        self._connect_task: asyncio.Task | None = None
        self.tasks: dict[str, asyncio.Task] = {}

    # ── OAuth plumbing ────────────────────────────────────────────────────
    async def _on_redirect(self, url: str) -> None:
        """The SDK needs a person to sign in: publish the URL for the panel to open."""
        self.auth_url, self.state = url, "awaiting_browser"
        self._pending = asyncio.get_running_loop().create_future()

    async def _on_callback(self):
        from mcp.client.auth import AuthorizationCodeResult
        try:
            params = await asyncio.wait_for(asyncio.shield(self._pending), AUTH_WAIT_S)
        finally:
            self.auth_url = None
        if params.get("error"):
            raise RuntimeError(f"Alloy sign-in failed: {params.get('error')} {params.get('error_description') or ''}".strip())
        self.state = "connecting"
        return AuthorizationCodeResult(code=params.get("code") or "", state=params.get("state"), iss=params.get("iss"))

    def handle_callback(self, params: dict) -> bool:
        if self._pending is None or self._pending.done():
            return False
        self._pending.set_result(params)
        return True

    @asynccontextmanager
    async def session(self):
        """An initialised MCP client session, signing in through the browser if needed."""
        import httpx2
        from mcp import Client
        from mcp.client.auth import OAuthClientProvider
        from mcp.client.streamable_http import streamable_http_client
        from mcp.shared.auth import OAuthClientMetadata

        if not self.redirect_uri:
            raise RuntimeError("press Connect Alloy in the web app first")
        provider = OAuthClientProvider(
            server_url=SERVER_URL,
            client_metadata=OAuthClientMetadata(
                client_name="Terrain Trials (local)", redirect_uris=[self.redirect_uri],
                grant_types=["authorization_code", "refresh_token"], response_types=["code"],
                token_endpoint_auth_method="none"),
            storage=FileTokenStorage(self.redirect_uri),
            redirect_handler=self._on_redirect,
            callback_handler=self._on_callback,
        )
        async with httpx2.AsyncClient(auth=provider, timeout=httpx2.Timeout(30, read=CALL_TIMEOUT_S)) as http:
            async with Client(streamable_http_client(SERVER_URL, http_client=http), read_timeout_seconds=CALL_TIMEOUT_S,
                              client_info=_client_info()) as client:
                yield client

    # ── connect / status ──────────────────────────────────────────────────
    def connect(self, redirect_uri: str) -> dict:
        if self._connect_task and not self._connect_task.done():
            return self.status()
        self.redirect_uri, self.error = redirect_uri, None
        data = _read(OAUTH_FILE)
        data["redirect_uri"] = redirect_uri
        _write_private(OAUTH_FILE, data)
        self.state = "connecting"
        self._connect_task = asyncio.get_running_loop().create_task(self._connect())
        return self.status()

    async def _connect(self) -> None:
        try:
            async with self.session() as client:
                tools = await _list_tools(client)
            _write_private(TOOLS_FILE, {"server": SERVER_URL, "listed_at": _now(), "tools": tools})
            self.state, self.error = "connected", None
        except BaseException as exc:  # noqa: BLE001 - surfaced in the panel
            self.state, self.error = "error", _err(exc)
            if not isinstance(exc, Exception):
                raise

    async def refresh_tools(self) -> list[dict]:
        async with self.session() as client:
            tools = await _list_tools(client)
        _write_private(TOOLS_FILE, {"server": SERVER_URL, "listed_at": _now(), "tools": tools})
        self.state = "connected"
        return tools

    def disconnect(self) -> dict:
        for p in (OAUTH_FILE, TOOLS_FILE):
            p.unlink(missing_ok=True)
        self.state, self.auth_url, self.error, self.redirect_uri = "disconnected", None, None, None
        return self.status()

    def status(self) -> dict:
        t = _read(TOOLS_FILE)
        names = [x["name"] for x in t.get("tools") or []]
        req = request_tool_name()
        return {"server": SERVER_URL, "state": self.state, "auth_url": self.auth_url, "error": self.error,
                "signed_in": bool(_read(OAUTH_FILE).get("tokens")), "tools": names, "tools_listed_at": t.get("listed_at"),
                "request_tool": req if req in names else None, "redirect_uri": self.redirect_uri}

    def tools(self) -> list[dict]:
        return _read(TOOLS_FILE).get("tools") or []

    async def ask(self, tool: dict, question: str, on_progress, confirmation: dict | None = None) -> dict:
        """Ask Alloy's agent (or approve a held action) and wait for the final reply.

        Returns {"reply": final ask_alloy-shaped dict, "artifacts": show_artifacts result or None}."""
        tools = {t["name"]: t for t in self.tools()}
        async with self.session() as client:
            async def call(name, args):
                if "context" in ((tools.get(name) or {}).get("input_schema") or {}).get("properties", {}):
                    args = args | {"context": ANALYTICS}
                res = result_dict(await client.call_tool(name, args, read_timeout_seconds=CALL_TIMEOUT_S))
                body = reply_body(res)
                if res["is_error"]:
                    raise RuntimeError(f"{name} failed: {res['text'][:500] or body}")
                return body

            if confirmation:
                reply = await call(CONFIRM_TOOL, confirmation)
            else:
                reply = await call(tool["name"], request_arguments(tool, question))
            conv = reply.get("conversation_id")
            cursors = reply.get("progress_cursors")
            loop = asyncio.get_running_loop()
            deadline = loop.time() + MAX_WAIT_S
            last_seq = None
            while reply.get("status") in ("working", "queued"):
                p = reply.get("progress") or {}
                if p.get("message_sequence") != last_seq:
                    last_seq = p.get("message_sequence")
                    await on_progress(reply)
                if loop.time() > deadline:
                    break
                waiting = reply.get("waiting_on") or ([conv] if conv else [])
                res = await call(POLL_TOOL, {"conversation_ids": waiting, "wait_seconds": 45, "progress_cursors": cursors,
                                             "finish_now": loop.time() > deadline - 60})
                cursors = res.get("progress_cursors") or cursors
                mine = [a for a in res.get("answers") or [] if not conv or a.get("conversation_id") in (None, conv)]
                if mine:
                    reply = mine[-1] | {"conversation_id": mine[-1].get("conversation_id") or conv}
                else:
                    still = [w for w in res.get("still_working") or [] if not conv or w.get("conversation_id") in (None, conv)]
                    if still:
                        reply = reply | {"progress": still[0].get("progress") or reply.get("progress"),
                                         "current_step": still[0].get("current_step")}
                    elif not res.get("waiting_on") and res.get("answers") == []:
                        reply = reply | {"status": "failed", "error": res.get("message") or "Alloy has no answer pending for this conversation"}
            ids = artifact_ids(reply)
            shown = None
            if ids and SHOW_TOOL in tools:
                try:
                    shown = await call(SHOW_TOOL, {"artifact_ids": ids[:10]})
                except Exception as exc:  # noqa: BLE001 - links are a bonus
                    shown = {"error": _err(exc)}
        self.state = "connected"
        return {"reply": reply, "artifacts": shown}

    async def call(self, name: str, arguments: dict) -> dict:
        async with self.session() as client:
            res = await client.call_tool(name, arguments, read_timeout_seconds=CALL_TIMEOUT_S)
        self.state = "connected"
        return result_dict(res)


# ── helpers (pure, tested) ──────────────────────────────────────────────────

def _client_info():
    try:
        from mcp_types import Implementation
        return Implementation(name="terrain-trials", version="0.1")
    except Exception:  # pragma: no cover
        return None


async def _list_tools(client) -> list[dict]:
    out, cursor = [], None
    for _ in range(20):
        res = await client.list_tools(cursor=cursor)
        out += [{"name": t.name, "title": t.title, "description": t.description, "input_schema": t.input_schema} for t in res.tools]
        cursor = getattr(res, "next_cursor", None)
        if not cursor:
            break
    return out


def _err(exc: BaseException) -> str:
    """Flatten exception groups (anyio task groups wrap transport errors) into one readable line."""
    inner = getattr(exc, "exceptions", None)
    if inner:
        return "; ".join(_err(e) for e in inner)
    return f"{type(exc).__name__}: {exc}"


def request_arguments(tool: dict, text: str) -> dict:
    """Map the investigation text onto the request tool's input schema.

    Uses the string property with a conventional name, else the only string property. Raises if the
    schema has other required properties, because their meaning is unknown."""
    schema = tool.get("input_schema") or {}
    props = schema.get("properties") or {}
    required = list(schema.get("required") or [])
    strings = [k for k, v in props.items() if (v or {}).get("type") == "string"]
    key = next((k for k in _TEXT_KEYS if k in strings), None)
    if key is None:
        req_strings = [k for k in required if k in strings]
        key = req_strings[0] if len(req_strings) == 1 else (strings[0] if len(strings) == 1 else None)
    if key is None:
        raise ValueError(f"cannot tell which argument of {tool.get('name')} takes the request text; schema: {json.dumps(schema)[:600]}")
    missing = [k for k in required if k != key]
    if missing:
        raise ValueError(f"{tool.get('name')} also requires {missing}, which this app does not know how to fill; schema: {json.dumps(schema)[:600]}")
    return {key: text}


def result_dict(res) -> dict:
    texts, other = [], []
    for c in res.content or []:
        if getattr(c, "type", None) == "text":
            texts.append(c.text)
        else:
            other.append(c.model_dump(mode="json", exclude_none=True))
    return {"text": "\n\n".join(texts), "structured": res.structured_content, "other_content": other, "is_error": bool(res.is_error)}


def reply_body(res: dict) -> dict:
    """The tool's JSON reply: structured content, or the text parsed as JSON."""
    if isinstance(res.get("structured"), dict):
        sc = res["structured"]
        return sc.get("result") if set(sc) == {"result"} and isinstance(sc.get("result"), dict) else sc
    try:
        v = json.loads(res.get("text") or "")
        return v if isinstance(v, dict) else {"answer": res.get("text")}
    except json.JSONDecodeError:
        return {"answer": res.get("text")}


def artifact_ids(reply: dict) -> list[str]:
    out: list[str] = []
    for a in (reply.get("artifacts") or []) + ((reply.get("progress") or {}).get("artifacts") or []):
        i = a if isinstance(a, str) else (a or {}).get("id") or (a or {}).get("artifact_id")
        if i and i not in out:
            out.append(i)
    return out


def answer_text(reply: dict) -> str:
    """What Alloy wrote: the agent's answer, the lookup's evidence, or the partial answer of a failed question."""
    for k in ("answer", "partial_answer"):
        if isinstance(reply.get(k), str) and reply[k].strip():
            return reply[k]
    if reply.get("evidence"):
        return json.dumps(reply["evidence"], indent=2, default=str)
    return ""


_URL = re.compile(r"https?://[^\s)\]>\"'`\\]+")  # stops at a backslash: links inside JSON-escaped text


def alloy_links(*texts: Any) -> list[str]:
    """Links to Alloy pages (reports, missions) found in a tool result, in order of appearance."""
    seen: list[str] = []
    for t in texts:
        s = t if isinstance(t, str) else json.dumps(t, default=str) if t is not None else ""
        for u in _URL.findall(s):
            u = u.rstrip(".,;:")
            if "usealloy.ai" in u and "/mcp" not in u and u not in seen:
                seen.append(u)
    return seen


def report_link(links: list[str]) -> str | None:
    return next((u for u in links if "report" in u), links[0] if links else None)


manager = AlloyMCP()
