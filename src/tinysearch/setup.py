"""Install required local browser and embedding bundles.

All output goes to stderr, matching `doctor`, this can run adjacent to an
MCP stdio server, so stdout must stay clean.
"""

from __future__ import annotations

import sys

from tinysearch.services.browser_bundle_service import install_chromium
from tinysearch.services.embedding_service import normalize_embedding_backend
from tinysearch.services.tinysearch_config_service import load_tinysearch_config


def _log(message: str) -> None:
    print(message, file=sys.stderr, flush=True)


def run(with_system_deps: bool = False, clients: str | None = None, assume_yes: bool = False) -> int:
    status = 0
    if clients:
        # First, so the question about client changes doesn't wait behind the downloads.
        from tinysearch.client_setup import configure_clients, parse_clients

        try:
            names = parse_clients(clients)
        except ValueError as exc:
            _log(f"setup: {exc}")
            return 2
        status = configure_clients(names, assume_yes=assume_yes)

    config = load_tinysearch_config()
    if str(config.get("browser_url") or "").strip():
        _log("browser_url is configured; skipping bundled Chromium install")
    else:
        install_chromium(with_system_deps)

    if normalize_embedding_backend(str(config["embedding_backend"])) == "onnx":
        from tinysearch.services.onnx_bundle_service import ensure_onnx_bundle_sync

        _log(f"downloading ONNX embedding bundle model={config['embedding_model']!r}")
        ensure_onnx_bundle_sync(str(config["embedding_model"]))
    else:
        _log(
            f"embedding_backend={config['embedding_backend']!r}; "
            "skipping ONNX model download"
        )

    _log("setup complete")
    return status
