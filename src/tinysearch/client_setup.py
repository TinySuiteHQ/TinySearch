"""Add TinySearch to MCP clients' configuration: `tinysearch setup --clients`.

Each client gets the same stdio entry the README shows. Claude Code is set up
through its own `claude mcp add` command; the other clients keep MCP servers
in a JSON file, where the entry is merged in and every other setting is kept.

Nothing is changed without being shown first. A client that already has a
`tinysearch` entry keeps it as it is, so running this twice changes nothing and
a customized entry (with its own environment variables, say) is never
replaced. A file that is not plain JSON (one with comments, for instance) is
left alone, and the entry to paste is printed instead.

All output goes to stderr, like the rest of `setup`.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

SERVER_NAME = "tinysearch"
COMMAND = "uvx"
ARGS = ("--python", "3.12", "--from", "tinysuite-search[server]", "tinysearch")

CLAUDE_CODE = "claude-code"
CLIENTS = (CLAUDE_CODE, "claude-desktop", "cursor", "windsurf", "vscode")
DETECTED = "detected"


@dataclass(frozen=True)
class JsonClient:
    """A client that keeps its MCP servers in a JSON file under `key`."""

    name: str
    path: Path
    key: str
    entry: dict[str, Any]


@dataclass
class Plan:
    client: str
    action: str  # "add", "present", "manual" or "missing"
    target: str
    detail: str = ""
    write: Callable[[], None] | None = None


def _entry(*, typed: bool = False) -> dict[str, Any]:
    entry: dict[str, Any] = {"command": COMMAND, "args": list(ARGS)}
    return {"type": "stdio", **entry} if typed else entry


def _app_config_dir(home: Path, platform: str, env: Mapping[str, str]) -> Path:
    """Where desktop apps keep per-user settings on this platform."""
    if platform == "darwin":
        return home / "Library" / "Application Support"
    if platform.startswith("win"):
        return Path(env.get("APPDATA") or home / "AppData" / "Roaming")
    return Path(env.get("XDG_CONFIG_HOME") or home / ".config")


def json_clients(home: Path, platform: str, env: Mapping[str, str]) -> dict[str, JsonClient]:
    apps = _app_config_dir(home, platform, env)
    return {
        "claude-desktop": JsonClient(
            "claude-desktop", apps / "Claude" / "claude_desktop_config.json", "mcpServers", _entry()
        ),
        "cursor": JsonClient("cursor", home / ".cursor" / "mcp.json", "mcpServers", _entry()),
        "windsurf": JsonClient(
            "windsurf", home / ".codeium" / "windsurf" / "mcp_config.json", "mcpServers", _entry()
        ),
        "vscode": JsonClient("vscode", apps / "Code" / "User" / "mcp.json", "servers", _entry(typed=True)),
    }


def detected_clients(
    home: Path, platform: str, env: Mapping[str, str], which: Callable[[str], str | None] = shutil.which
) -> list[str]:
    """Clients installed here: Claude Code's command is on PATH, or a client's settings folder exists."""
    found = [CLAUDE_CODE] if which("claude") else []
    for name, client in json_clients(home, platform, env).items():
        if client.path.parent.is_dir():
            found.append(name)
    return found


def parse_clients(value: str) -> list[str]:
    """Client names from `--clients`: a comma-separated list, or `detected`."""
    names = [part.strip().lower() for part in value.split(",") if part.strip()]
    if not names:
        raise ValueError("--clients needs at least one client")
    unknown = [name for name in names if name not in (*CLIENTS, DETECTED)]
    if unknown:
        raise ValueError(f"unknown client {unknown[0]!r}; choose from {', '.join((*CLIENTS, DETECTED))}")
    return names


def _snippet(client: JsonClient) -> str:
    return json.dumps({client.key: {SERVER_NAME: client.entry}}, indent=2)


def plan_json_client(client: JsonClient) -> Plan:
    target = str(client.path)
    if client.path.exists():
        try:
            config = json.loads(client.path.read_text(encoding="utf-8") or "{}")
        except (OSError, ValueError) as exc:
            return Plan(
                client.name,
                "manual",
                target,
                f"not plain JSON ({exc.__class__.__name__}); add this yourself:\n{_snippet(client)}",
            )
        if not isinstance(config, dict) or not isinstance(config.get(client.key, {}), dict):
            return Plan(client.name, "manual", target, f"unexpected layout; add this yourself:\n{_snippet(client)}")
    else:
        config = {}
    servers = config.get(client.key, {})
    if SERVER_NAME in servers:
        return Plan(client.name, "present", target, "already has a tinysearch entry; left as is")

    def write() -> None:
        updated = dict(config)
        updated[client.key] = {**servers, SERVER_NAME: client.entry}
        client.path.parent.mkdir(parents=True, exist_ok=True)
        if client.path.exists():
            shutil.copy2(client.path, client.path.with_name(client.path.name + ".bak"))
        client.path.write_text(json.dumps(updated, indent=2) + "\n", encoding="utf-8")

    return Plan(client.name, "add", target, f'add "{SERVER_NAME}" under "{client.key}":\n{_snippet(client)}', write)


def _claude_code_command() -> list[str]:
    return ["claude", "mcp", "add", "--scope", "user", SERVER_NAME, "--", COMMAND, *ARGS]


def plan_claude_code(
    which: Callable[[str], str | None] = shutil.which,
    run: Callable[..., subprocess.CompletedProcess] = subprocess.run,
) -> Plan:
    command = _claude_code_command()
    shown = " ".join(f'"{part}"' if "[" in part else part for part in command)
    if not which("claude"):
        return Plan(CLAUDE_CODE, "missing", "claude", f"the claude command is not on PATH; run this once it is:\n{shown}")
    found = run(["claude", "mcp", "get", SERVER_NAME], capture_output=True, text=True, check=False)
    if found.returncode == 0:
        return Plan(CLAUDE_CODE, "present", "claude mcp", "already has a tinysearch server; left as is")

    def write() -> None:
        result = run(command, capture_output=True, text=True, check=False)
        if result.returncode != 0:
            raise RuntimeError((result.stderr or result.stdout or "claude mcp add failed").strip())

    return Plan(CLAUDE_CODE, "add", "claude mcp", f"run: {shown}", write)


def _log(message: str) -> None:
    print(message, file=sys.stderr, flush=True)


def _confirm(prompt: str) -> bool:
    if not sys.stdin or not sys.stdin.isatty():
        return False
    sys.stderr.write(prompt)
    sys.stderr.flush()
    return sys.stdin.readline().strip().lower() in ("y", "yes")


def configure_clients(
    names: list[str],
    *,
    assume_yes: bool = False,
    home: Path | None = None,
    platform: str = sys.platform,
    env: Mapping[str, str] = os.environ,
    which: Callable[[str], str | None] = shutil.which,
    run: Callable[..., subprocess.CompletedProcess] = subprocess.run,
    confirm: Callable[[str], bool] = _confirm,
) -> int:
    """Show what adding TinySearch to each client changes, then make the changes once confirmed."""
    home = home or Path.home()
    if DETECTED in names:
        found = detected_clients(home, platform, env, which)
        names = [name for name in names if name != DETECTED] + found
        if not found:
            _log("no MCP clients detected; name them instead, e.g. --clients cursor")
    names = list(dict.fromkeys(names))
    clients = json_clients(home, platform, env)
    plans = [
        plan_claude_code(which, run) if name == CLAUDE_CODE else plan_json_client(clients[name]) for name in names
    ]
    for plan in plans:
        _log(f"[{plan.client}] {plan.target}: {plan.detail}")
    changes = [plan for plan in plans if plan.write is not None]
    if not changes:
        return 0 if all(plan.action == "present" for plan in plans) else 1
    if not assume_yes and not confirm(f"Make {len(changes)} change(s) above? [y/N] "):
        _log("no changes made (pass --yes to make them without asking)")
        return 1
    failed = False
    for plan in changes:
        try:
            plan.write()  # type: ignore[misc]
        except Exception as exc:  # noqa: BLE001 - report and go on with the other clients
            failed = True
            _log(f"[{plan.client}] failed: {exc}")
        else:
            _log(f"[{plan.client}] added; restart the client to load TinySearch")
    return 1 if failed or any(plan.action in ("manual", "missing") for plan in plans) else 0
