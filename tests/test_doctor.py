from __future__ import annotations

import contextlib
import io
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from tinysearch import doctor


class DoctorOutputTests(unittest.TestCase):
    def test_run_never_writes_to_stdout(self) -> None:
        with patch.object(
            doctor, "_check_chromium", return_value=(True, "ok")
        ), patch.object(doctor, "_check_model", return_value=(True, "ok")), patch.object(
            doctor, "_check_writable", return_value=(True, "ok")
        ):
            stdout = io.StringIO()
            with contextlib.redirect_stdout(stdout):
                exit_code = doctor.run()

        self.assertEqual(stdout.getvalue(), "")
        self.assertEqual(exit_code, 0)

    def test_run_returns_nonzero_when_any_check_fails(self) -> None:
        with patch.object(
            doctor, "_check_chromium", return_value=(False, "missing")
        ), patch.object(doctor, "_check_model", return_value=(True, "ok")), patch.object(
            doctor, "_check_writable", return_value=(True, "ok")
        ):
            exit_code = doctor.run()

        self.assertEqual(exit_code, 1)

    def test_run_never_downloads_the_model(self) -> None:
        with patch(
            "tinysearch.services.onnx_bundle_service.ensure_onnx_bundle_sync"
        ) as ensure, patch.object(
            doctor, "_check_chromium", return_value=(True, "ok")
        ), patch.object(doctor, "_check_writable", return_value=(True, "ok")):
            doctor.run()

        ensure.assert_not_called()

    def test_run_checks_the_configured_browser_instead_of_bundled_chromium(self) -> None:
        config = {
            "browser_url": "https://token@example.test/cdp?secret=value",
            "browser_fallback_url": "playwright+ws://fallback:3000/x",
            "embedding_backend": "openai_compatible",
            "embedding_model": "x",
        }
        with patch.object(
            doctor, "load_tinysearch_config", return_value=config
        ), patch.object(
            doctor, "_check_browser_endpoint", return_value=(True, "ok")
        ) as check_browser, patch.object(doctor, "_check_chromium") as check_chromium, patch.object(
            doctor, "_check_writable", return_value=(True, "ok")
        ):
            exit_code = doctor.run()

        self.assertEqual(exit_code, 0)
        (main_label, main), (fallback_label, fallback) = (
            call.args for call in check_browser.call_args_list
        )
        self.assertEqual((main_label, main.protocol, main.url), ("browser", "cdp", config["browser_url"]))
        self.assertEqual(
            (fallback_label, fallback.protocol, fallback.url),
            ("fallback browser", "playwright", "ws://fallback:3000/x"),
        )
        check_chromium.assert_not_called()

    def test_names_the_earlier_browser_url_setting(self) -> None:
        with patch.dict(os.environ, {"TINYSEARCH_BROWSER_CDP_URL": "http://b:9222"}):
            self.assertEqual(doctor._old_browser_url_name(Path("/nonexistent.json")), "TINYSEARCH_BROWSER_CDP_URL")
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, {}, clear=True):
            path = Path(tmp) / "config.json"
            path.write_text('{"browser_cdp_url": "http://b:9222"}', encoding="utf-8")
            self.assertIn("browser_cdp_url", doctor._old_browser_url_name(path))
            path.write_text('{"browser_url": "http://b:9222"}', encoding="utf-8")
            self.assertIsNone(doctor._old_browser_url_name(path))


class DoctorCheckModelTests(unittest.TestCase):
    def test_reports_missing_bundle(self) -> None:
        config = {"embedding_backend": "onnx", "embedding_model": "fast"}
        with patch("tinysearch.doctor.resolve_local_embedding_model_spec") as resolve:
            resolve.return_value.local_dir = Path("/nonexistent/bundle/dir")
            resolve.return_value.onnx_paths = ("model.onnx",)
            ok, message = doctor._check_model(config)

        self.assertFalse(ok)
        self.assertIn("missing", message)

    def test_skips_non_onnx_backend(self) -> None:
        ok, _message = doctor._check_model(
            {"embedding_backend": "openai_compatible", "embedding_model": "x"}
        )
        self.assertTrue(ok)


if __name__ == "__main__":
    unittest.main()
