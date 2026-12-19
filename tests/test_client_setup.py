from __future__ import annotations

import json
import subprocess
import tempfile
import unittest
from pathlib import Path

from tinysearch import client_setup


class FakeClaude:
    """Stands in for the `claude` command: records calls, knows whether tinysearch is added."""

    def __init__(self, *, has_server: bool = False, add_fails: bool = False) -> None:
        self.has_server = has_server
        self.add_fails = add_fails
        self.calls: list[list[str]] = []

    def __call__(self, command: list[str], **_: object) -> subprocess.CompletedProcess:
        self.calls.append(command)
        if command[:3] == ["claude", "mcp", "get"]:
            return subprocess.CompletedProcess(command, 0 if self.has_server else 1, "", "")
        if self.add_fails:
            return subprocess.CompletedProcess(command, 1, "", "permission denied")
        self.has_server = True
        return subprocess.CompletedProcess(command, 0, "", "")


def _no_claude(_: str) -> None:
    return None


def _has_claude(_: str) -> str:
    return "/usr/local/bin/claude"


class ClientSetupTests(unittest.TestCase):
    def setUp(self) -> None:
        self._folder = tempfile.TemporaryDirectory()
        self.home = Path(self._folder.name)

    def tearDown(self) -> None:
        self._folder.cleanup()

    def _configure(self, names: list[str], **kwargs: object) -> int:
        options: dict[str, object] = {
            "home": self.home,
            "platform": "darwin",
            "env": {},
            "which": _no_claude,
            "confirm": lambda _: True,
        }
        options.update(kwargs)
        return client_setup.configure_clients(names, **options)  # type: ignore[arg-type]

    def _cursor_file(self) -> Path:
        return self.home / ".cursor" / "mcp.json"

    def test_adds_the_entry_and_keeps_other_servers(self) -> None:
        path = self._cursor_file()
        path.parent.mkdir(parents=True)
        path.write_text(json.dumps({"mcpServers": {"other": {"command": "x"}}, "theme": "dark"}))

        self.assertEqual(self._configure(["cursor"]), 0)

        config = json.loads(path.read_text())
        self.assertEqual(config["theme"], "dark")
        self.assertEqual(config["mcpServers"]["other"], {"command": "x"})
        self.assertEqual(
            config["mcpServers"]["tinysearch"],
            {"command": "uvx", "args": ["--python", "3.12", "--from", "tinysuite-search[server]", "tinysearch"]},
        )
        self.assertTrue(path.with_name("mcp.json.bak").exists())

    def test_creates_a_missing_file(self) -> None:
        self.assertEqual(self._configure(["windsurf"]), 0)
        path = self.home / ".codeium" / "windsurf" / "mcp_config.json"
        self.assertIn("tinysearch", json.loads(path.read_text())["mcpServers"])
        self.assertFalse(path.with_name("mcp_config.json.bak").exists())

    def test_vscode_uses_its_own_key_and_a_typed_entry(self) -> None:
        self.assertEqual(self._configure(["vscode"]), 0)
        path = self.home / "Library" / "Application Support" / "Code" / "User" / "mcp.json"
        self.assertEqual(json.loads(path.read_text())["servers"]["tinysearch"]["type"], "stdio")

    def test_claude_desktop_follows_the_platform(self) -> None:
        self.assertEqual(self._configure(["claude-desktop"], platform="linux", env={"XDG_CONFIG_HOME": str(self.home / "cfg")}), 0)
        self.assertTrue((self.home / "cfg" / "Claude" / "claude_desktop_config.json").exists())

    def test_running_twice_changes_nothing(self) -> None:
        self._configure(["cursor"])
        before = self._cursor_file().read_text()
        asked: list[str] = []

        self.assertEqual(self._configure(["cursor"], confirm=lambda prompt: asked.append(prompt) or True), 0)

        self.assertEqual(self._cursor_file().read_text(), before)
        self.assertEqual(asked, [])

    def test_a_customized_entry_is_left_as_is(self) -> None:
        path = self._cursor_file()
        path.parent.mkdir(parents=True)
        custom = {"mcpServers": {"tinysearch": {"command": "tinysearch", "env": {"TINYSEARCH_X": "1"}}}}
        path.write_text(json.dumps(custom))

        self.assertEqual(self._configure(["cursor"]), 0)

        self.assertEqual(json.loads(path.read_text()), custom)

    def test_a_file_with_comments_is_not_touched(self) -> None:
        path = self._cursor_file()
        path.parent.mkdir(parents=True)
        path.write_text('{\n  // my servers\n  "mcpServers": {}\n}\n')

        self.assertEqual(self._configure(["cursor"]), 1)

        self.assertIn("// my servers", path.read_text())

    def test_nothing_is_written_without_a_yes(self) -> None:
        self.assertEqual(self._configure(["cursor"], confirm=lambda _: False), 1)
        self.assertFalse(self._cursor_file().exists())

    def test_assume_yes_skips_the_question(self) -> None:
        def refuse(_: str) -> bool:
            raise AssertionError("asked")

        self.assertEqual(self._configure(["cursor"], assume_yes=True, confirm=refuse), 0)
        self.assertTrue(self._cursor_file().exists())

    def test_claude_code_goes_through_its_own_command(self) -> None:
        claude = FakeClaude()

        self.assertEqual(self._configure(["claude-code"], which=_has_claude, run=claude), 0)

        self.assertEqual(
            claude.calls[-1],
            ["claude", "mcp", "add", "--scope", "user", "tinysearch", "--", "uvx", *client_setup.ARGS],
        )

    def test_claude_code_with_tinysearch_already_added_is_left_as_is(self) -> None:
        claude = FakeClaude(has_server=True)

        self.assertEqual(self._configure(["claude-code"], which=_has_claude, run=claude), 0)

        self.assertEqual([call[:3] for call in claude.calls], [["claude", "mcp", "get"]])

    def test_a_failed_client_is_reported_and_the_others_still_run(self) -> None:
        claude = FakeClaude(add_fails=True)

        self.assertEqual(self._configure(["claude-code", "cursor"], which=_has_claude, run=claude), 1)

        self.assertTrue(self._cursor_file().exists())

    def test_without_the_claude_command_the_command_to_run_is_shown(self) -> None:
        plan = client_setup.plan_claude_code(which=_no_claude)
        self.assertEqual(plan.action, "missing")
        self.assertIn('claude mcp add --scope user tinysearch -- uvx --python 3.12 --from "tinysuite-search[server]"', plan.detail)

    def test_detected_finds_installed_clients(self) -> None:
        (self.home / ".cursor").mkdir()
        self.assertEqual(
            client_setup.detected_clients(self.home, "darwin", {}, which=_has_claude), ["claude-code", "cursor"]
        )

    def test_client_names_are_checked(self) -> None:
        self.assertEqual(client_setup.parse_clients("Cursor, vscode"), ["cursor", "vscode"])
        with self.assertRaisesRegex(ValueError, "unknown client 'atom'"):
            client_setup.parse_clients("cursor,atom")
        with self.assertRaises(ValueError):
            client_setup.parse_clients(" , ")


if __name__ == "__main__":
    unittest.main()
