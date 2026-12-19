"""Inspect configuration, browser, model, and writable directories without downloading anything.

All output goes to stderr, this can run while an MCP stdio server is
elsewhere on the same machine, so stdout must stay clean.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any

from tinysearch.services.browser_endpoint import (
    BrowserEndpoint,
    connect_sync,
    fallback_browser_endpoint,
    main_browser_endpoint,
)
from tinysearch.services.embedding_service import (
    normalize_embedding_backend,
    resolve_local_embedding_model_spec,
)
from tinysearch.services.tinysearch_config_service import (
    load_tinysearch_config,
    resolve_tinysearch_config_path,
)


def _log(message: str) -> None:
    print(message, file=sys.stderr, flush=True)


def _check_chromium() -> tuple[bool, str]:
    try:
        from playwright.sync_api import sync_playwright
    except ImportError:
        return False, "playwright is not installed"
    from tinysearch.services.browser_bundle_service import (
        headless_shell_dir,
        headless_shell_installed,
    )

    try:
        with sync_playwright() as p:
            executable = Path(p.chromium.executable_path)
    except Exception as exc:
        return False, f"could not resolve the Chromium executable path: {exc}"
    shell = headless_shell_dir(executable)
    if shell is None:
        return False, f"could not find Chromium's headless shell folder from {executable}"
    if headless_shell_installed(executable):
        return True, str(shell)
    return False, f"Chromium headless shell not found at {shell} (run `tinysearch setup`)"


def _check_browser_endpoint(label: str, endpoint: BrowserEndpoint) -> tuple[bool, str]:
    """Connect to a browser at ``browser_url`` or ``browser_fallback_url`` and report it."""
    where = f"{label} at {endpoint.display()} ({endpoint.protocol})"
    try:
        from playwright.sync_api import sync_playwright
    except ImportError:
        return False, "playwright is not installed"
    try:
        with sync_playwright() as playwright:
            browser = connect_sync(playwright, endpoint, timeout_ms=15_000)
            try:
                version = browser.version
            finally:
                browser.close()
    except Exception as exc:
        hint = ""
        if endpoint.protocol == "playwright" and "version" in str(exc).lower():
            from importlib.metadata import version as package_version

            hint = f"; it must run Playwright {package_version('playwright')}, the version TinySearch uses"
        return False, f"could not connect to {where} ({type(exc).__name__}){hint}"
    return True, f"connected to {where}, browser {version}"


def _old_browser_url_name(config_path: Path) -> str | None:
    """Where browser_url is set under its earlier name browser_cdp_url, if it is."""
    if os.environ.get("TINYSEARCH_BROWSER_CDP_URL", "").strip():
        return "TINYSEARCH_BROWSER_CDP_URL"
    try:
        raw = json.loads(config_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if isinstance(raw, dict) and str(raw.get("browser_cdp_url") or "").strip():
        return f"browser_cdp_url in {config_path}"
    return None


def _check_model(config: dict[str, Any]) -> tuple[bool, str]:
    backend = normalize_embedding_backend(str(config["embedding_backend"]))
    if backend != "onnx":
        return True, f"embedding_backend={backend!r}; no local ONNX bundle required"
    spec = resolve_local_embedding_model_spec(str(config["embedding_model"]))
    if any((spec.local_dir / rel).exists() for rel in spec.onnx_paths):
        return True, f"model bundle present at {spec.local_dir}"
    return False, f"model bundle missing at {spec.local_dir} (run `tinysearch setup`)"


def _check_writable(path: Path) -> tuple[bool, str]:
    target = path if path.is_dir() else path.parent
    try:
        target.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        return False, f"{target} could not be created: {exc}"
    if os.access(target, os.W_OK):
        return True, f"{target} is writable"
    return False, f"{target} is not writable"


def run() -> int:
    """Print a readiness report to stderr. Returns 0 if every check passes, else 1."""
    config_path = resolve_tinysearch_config_path()
    config = load_tinysearch_config()
    _log(
        f"config: {config_path} "
        f"({'found' if config_path.exists() else 'not found, using built-in defaults'})"
    )

    old_name = _old_browser_url_name(config_path)
    if old_name:
        _log(f"note: {old_name} is the earlier name of browser_url; it still works")
    main_browser = main_browser_endpoint(config)
    fallback_browser = fallback_browser_endpoint(config)
    checks = [
        ("browser", *_check_browser_endpoint("browser", main_browser))
        if main_browser is not None
        else ("chromium", *_check_chromium()),
        *(
            [("fallback browser", *_check_browser_endpoint("fallback browser", fallback_browser))]
            if fallback_browser is not None
            else []
        ),
        ("model", *_check_model(config)),
        ("config dir writable", *_check_writable(config_path.parent)),
    ]

    all_ok = True
    for name, ok, message in checks:
        _log(f"{name}: {'ok' if ok else 'MISSING'} - {message}")
        all_ok = all_ok and ok

    _log("all checks passed" if all_ok else "some checks failed; run `tinysearch setup`")
    return 0 if all_ok else 1
