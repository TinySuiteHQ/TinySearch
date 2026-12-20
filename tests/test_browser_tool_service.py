from __future__ import annotations

import asyncio
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

from tinysearch.config import normalize_config
from tinysearch.services import browser_tool_service as bt
from tinysearch.services.browser_runtime_service import PlaywrightRuntime, storage_state_for
from tinysearch.services.management_service import LOCAL_PRINCIPAL

TRUSTED = {"TINYSEARCH_TRUSTED_USER_HEADER": "X-TinySearch-User-Id",
           "TINYSEARCH_TRUSTED_PROXY_CIDRS": "127.0.0.0/8", "TINYSEARCH_TRUSTED_PROXY_TOKEN": "p" * 32}
SINGLE = {"TINYSEARCH_TRUSTED_USER_HEADER": "", "TINYSEARCH_TRUSTED_PROXY_CIDRS": ""}


class ToolSurfaceTests(unittest.TestCase):
    def test_exposes_exactly_thirteen_operations(self) -> None:
        self.assertEqual(len(bt.TOOL_NAMES), 13)

    def test_press_keys_carry_no_shortcut_modifiers(self) -> None:
        """press must not reach save, print or open shortcuts."""
        for key in bt.PRESS_KEYS:
            for modifier in ("Control", "Meta", "Alt"):
                self.assertNotIn(modifier, key)

    def test_no_code_execution_or_side_effecting_tools(self) -> None:
        for banned in (
            "evaluate",
            "run_code",
            "fill_form",
            "file_upload",
            "drag",
            "drop",
            "take_screenshot",
        ):
            self.assertNotIn(banned, bt.TOOL_NAMES)

    def test_playwright_floor_is_checked_at_runtime(self) -> None:
        """The aria_snapshot mode/depth API is recent and has changed shape before."""
        stub = MagicMock()
        stub.aria_snapshot = lambda self, *, timeout=None: None  # pre-1.59 shape
        with patch.dict("sys.modules", {"playwright.async_api": MagicMock(Locator=stub)}):
            with self.assertRaises(bt.BrowserToolError) as raised:
                bt.ensure_supported()
        self.assertIn("1.59", str(raised.exception))


class RefValidationTests(unittest.TestCase):
    def test_accepts_a_snapshot_ref(self) -> None:
        self.assertEqual(bt._validate_ref("e42"), "e42")

    def test_rejects_raw_selectors_and_injection_attempts(self) -> None:
        """A target must be a ref the model observed, never an arbitrary selector."""
        for bad in ("div.foo", "#id", "", "  ", "e1, script", 'a[href="x"]', "e1 >> nth=0"):
            with self.assertRaises(bt.BrowserToolError):
                bt._validate_ref(bad)


class CapTests(unittest.TestCase):
    def test_short_text_passes_through(self) -> None:
        self.assertEqual(bt.cap("hello", 100), "hello")

    def test_zero_budget_disables_capping(self) -> None:
        text = "x" * 5000
        self.assertEqual(bt.cap(text, 0), text)

    def test_oversized_text_is_trimmed_and_suggests_a_cheaper_call(self) -> None:
        result = bt.cap("y" * 5000, 100)
        self.assertTrue(result.startswith("y" * 100))
        self.assertIn("showing the first 100 of 5000", result)
        self.assertIn("everything after it was cut off", result)
        self.assertIn("smaller depth", result)


class BackendGateTests(unittest.TestCase):
    def test_browser_is_enabled_by_default(self) -> None:
        self.assertTrue(bt.browser_backend_enabled(normalize_config()))

    def test_off_disables_it(self) -> None:
        config = normalize_config({"browser_backend": "off"})
        self.assertFalse(bt.browser_backend_enabled(config))
        with self.assertRaises(bt.BrowserDisabledError):
            bt.get_session(config)

    def test_config_rejects_unknown_backend(self) -> None:
        with self.assertRaises(ValueError):
            normalize_config({"browser_backend": "node"})


class SessionBehaviourTests(unittest.IsolatedAsyncioTestCase):
    def _session(self, **overrides) -> bt.BrowserSession:
        session = bt.BrowserSession(normalize_config(overrides))
        session._page = MagicMock()
        session._page.is_closed.return_value = False
        session._page.url = "https://example.com"
        session._page.title = AsyncMock(return_value="T")
        session._page.wait_for_load_state = AsyncMock()
        session._page.aria_snapshot = AsyncMock(return_value="- body")
        session._context = MagicMock()
        session.start = AsyncMock()
        return session

    async def test_click_addresses_the_element_by_aria_ref(self) -> None:
        session = self._session()
        locator = MagicMock(click=AsyncMock())
        session._page.locator = MagicMock(return_value=locator)
        session._page.aria_snapshot = AsyncMock(return_value="- body")

        await session.click("e42")

        session._page.locator.assert_any_call("aria-ref=e42")
        locator.click.assert_awaited_once()

    async def test_click_refuses_a_raw_selector(self) -> None:
        session = self._session()
        with self.assertRaises(bt.BrowserToolError):
            await session.click("button.accept")

    async def test_look_requests_ai_mode(self) -> None:
        session = self._session()
        session._page.aria_snapshot = AsyncMock(return_value="- body [ref=e1]")

        await session.look()

        self.assertEqual(session._page.aria_snapshot.await_args.kwargs["mode"], "ai")

    async def test_configured_depth_is_applied(self) -> None:
        session = self._session(browser_snapshot_depth=4)
        session._page.aria_snapshot = AsyncMock(return_value="- body")

        await session.look()

        self.assertEqual(session._page.aria_snapshot.await_args.kwargs["depth"], 4)

    async def test_look_with_find_returns_only_matching_context(self) -> None:
        session = self._session()
        tree = "\n".join(f"- generic [ref=e{i}]: row {i}" for i in range(40))
        tree += '\n- button "Accept all" [ref=e79]'
        session._page.aria_snapshot = AsyncMock(return_value=tree)

        result = await session.look(find="Accept all")

        self.assertIn("[ref=e79]", result)
        self.assertLess(len(result), len(tree))

    async def test_acting_and_finding_are_one_call(self) -> None:
        """The point of the merge: a click reports back only what was asked for."""
        session = self._session()
        tree = "\n".join(f"- generic [ref=e{i}]: row {i}" for i in range(40))
        tree += '\n- heading "Results" [ref=e88]'
        session._page.aria_snapshot = AsyncMock(return_value=tree)
        session._page.locator = MagicMock(return_value=MagicMock(click=AsyncMock()))

        result = await session.click("e42", find="Results")

        self.assertIn("[ref=e88]", result)
        self.assertNotIn("row 7", result)

    async def test_no_matches_is_not_silently_a_full_tree(self) -> None:
        """An empty result is an answer about the page, not a reason to dump it."""
        session = self._session()
        session._page.aria_snapshot = AsyncMock(return_value="- body [ref=e1]: hello")

        result = await session.look(find="absent")

        self.assertIn("No matches", result)
        self.assertNotIn("[ref=e1]", result)

    async def test_find_matches_as_regex(self) -> None:
        session = self._session()
        tree = "\n".join(f"- generic [ref=e{i}]: row {i}" for i in range(40))
        tree += '\n- button "Accept all" [ref=e79]\n- button "Submit" [ref=e80]'
        session._page.aria_snapshot = AsyncMock(return_value=tree)

        result = await session.look(find="Accept all|Submit")

        self.assertIn("[ref=e79]", result)
        self.assertIn("[ref=e80]", result)

    async def test_find_falls_back_to_literal_when_not_valid_regex(self) -> None:
        """A leading '*' is invalid regex (nothing to repeat); it must still match literally."""
        session = self._session()
        tree = "\n".join(f"- generic [ref=e{i}]: row {i}" for i in range(40))
        tree += '\n- heading "*half off today" [ref=e79]'
        session._page.aria_snapshot = AsyncMock(return_value=tree)

        result = await session.look(find="*half off")

        self.assertIn("[ref=e79]", result)

    async def test_find_context_reaches_fields_nested_below_the_match(self) -> None:
        """A match on a title must not cut off the views/date nested under a
        sibling wrapper several levels below it -- the record boundary, not a
        fixed +/-2 line window, decides how much context comes back."""
        session = self._session()

        def video(n: int) -> str:
            return (
                f"  - generic [ref=v{n}] [cursor=pointer]:\n"
                f"    - link [ref=l{n}]:\n"
                f"      - /url: /watch?v=id{n}\n"
                f'      - generic [ref=d{n}]: {n}:00\n'
                f"    - generic [ref=i{n}]:\n"
                f"      - generic [ref=w{n}]:\n"
                f'        - heading "video number {n}" [ref=h{n}]\n'
                f"        - group [ref=g{n}]:\n"
                f'          - generic [ref=vc{n}]: {n}K views\n'
                f'          - generic "1 day ago" [ref=ts{n}]\n'
            )

        tree = "- generic [ref=list]:\n" + "".join(video(i) for i in range(6))
        session._page.aria_snapshot = AsyncMock(return_value=tree)

        result = await session.look(find="video number 3")

        self.assertIn("[ref=h3]", result)
        self.assertIn("3K views", result)
        self.assertIn("1 day ago", result)

    async def test_find_climbs_from_the_match_not_the_padded_window(self) -> None:
        """A regression guard: two matches inside one table row (the link's
        visible text and its /url both contain "diameter") must each expand
        to their own complete row, not a mangled or duplicated one -- the
        climb has to start from the match line itself, not from two lines
        above it, or it skips straight past the true immediate parent."""
        session = self._session()

        def row(name: str, n: int, value: str) -> str:
            return (
                f'  - row [ref=r{n}]:\n'
                f'    - rowheader [ref=rh{n}]:\n'
                f'      - link "{name}" [ref=l{n}]:\n'
                f'        - /url: https://en.wikipedia.org/wiki/{name.replace(" ", "_")}\n'
                f'    - cell [ref=c{n}]:\n'
                f'      - text: {value}\n'
            )

        fields = [
            ("Orbital period", "87.97 days"),
            ("Aphelion", "69,816,900 km"),
            ("Perihelion", "46,001,200 km"),
            ("Eccentricity", "0.205630"),
            ("Mean diameter", "4,879.4 km"),
            ("Angular diameter", "4.5-13 arcsec"),
            ("Mass", "3.3011e23 kg"),
        ]
        tree = "- table [ref=infobox]:\n" + "".join(row(n, i, v) for i, (n, v) in enumerate(fields))
        session._page.aria_snapshot = AsyncMock(return_value=tree)

        result = await session.look(find="diameter")

        self.assertEqual(result.count("[ref=c4]"), 1)
        self.assertEqual(result.count("[ref=c5]"), 1)
        self.assertIn("text: 4,879.4 km", result)
        self.assertIn("text: 4.5-13 arcsec", result)
        # Neighbouring records must not leak into a single video's match.
        self.assertNotIn("video number 2", result)
        self.assertNotIn("video number 4", result)

    async def test_select_chooses_the_option_on_the_referenced_element(self) -> None:
        session = self._session()
        locator = MagicMock(select_option=AsyncMock())
        session._page.locator = MagicMock(return_value=locator)

        await session.select("e7", "Newest first")

        session._page.locator.assert_any_call("aria-ref=e7")
        locator.select_option.assert_awaited_once_with("Newest first")

    async def test_select_refuses_a_raw_selector(self) -> None:
        session = self._session()
        with self.assertRaises(bt.BrowserToolError):
            await session.select("select#sort", "Newest first")

    def _scrolling_page(self, session, *, stop_after: int | None = None):
        """A page whose scroll position follows the wheel, up to `stop_after` moves."""
        page = session._page
        page.viewport_size = {"width": 1280, "height": 800}
        state = {"y": 0.0, "moves": 0}

        async def wheel(_x, delta):
            if stop_after is None or state["moves"] < stop_after:
                state["y"] += delta
                state["moves"] += 1

        page.mouse = MagicMock(wheel=AsyncMock(side_effect=wheel), move=AsyncMock())
        page.evaluate = AsyncMock(side_effect=lambda _expr: [0, state["y"], 0])
        page.wait_for_timeout = AsyncMock()
        return state

    async def test_scroll_defaults_to_one_screen_down_with_the_wheel(self) -> None:
        session = self._session()
        state = self._scrolling_page(session)

        await session.scroll()

        session._page.mouse.wheel.assert_awaited_once_with(0, 800 * 0.9)
        self.assertEqual(state["y"], 800 * 0.9)

    async def test_scroll_up_goes_one_screen_back(self) -> None:
        session = self._session()
        self._scrolling_page(session)
        await session.scroll(direction="up")
        session._page.mouse.wheel.assert_awaited_once_with(0, -800 * 0.9)

    async def test_scroll_bottom_steps_until_the_page_stops_moving(self) -> None:
        session = self._session()
        state = self._scrolling_page(session, stop_after=3)

        await session.scroll(direction="bottom")

        self.assertEqual(state["moves"], 3)
        # Three moves, then one wheel that did not move the page ends it.
        self.assertEqual(session._page.mouse.wheel.await_count, 4)

    async def test_scroll_bottom_stops_on_an_endless_page(self) -> None:
        session = self._session()
        self._scrolling_page(session)

        await session.scroll(direction="bottom")

        self.assertEqual(session._page.mouse.wheel.await_count, bt.SCROLL_MAX_SCREENS)

    async def test_scroll_brings_a_target_into_view(self) -> None:
        session = self._session()
        locator = MagicMock(scroll_into_view_if_needed=AsyncMock())
        session._page.locator = MagicMock(return_value=locator)
        session._page.mouse = MagicMock(wheel=AsyncMock())

        await session.scroll(target="e9")

        session._page.locator.assert_any_call("aria-ref=e9")
        locator.scroll_into_view_if_needed.assert_awaited_once()
        session._page.mouse.wheel.assert_not_awaited()

    async def test_scroll_rejects_an_unknown_direction_and_target_with_direction(self) -> None:
        session = self._session()
        with self.assertRaises(bt.BrowserToolError):
            await session.scroll(direction="sideways")
        with self.assertRaises(bt.BrowserToolError):
            await session.scroll(target="e9", direction="down")

    async def test_hover_rests_on_the_referenced_element(self) -> None:
        session = self._session()
        locator = MagicMock(hover=AsyncMock())
        session._page.locator = MagicMock(return_value=locator)

        await session.hover("e5")

        session._page.locator.assert_any_call("aria-ref=e5")
        locator.hover.assert_awaited_once()

    async def test_back_and_forward_move_through_history(self) -> None:
        session = self._session()
        session._page.go_back = AsyncMock(return_value=MagicMock())
        session._page.go_forward = AsyncMock(return_value=MagicMock())

        await session.back()
        await session.forward()

        session._page.go_back.assert_awaited_once()
        session._page.go_forward.assert_awaited_once()

    async def test_back_and_forward_say_when_there_is_nowhere_to_go(self) -> None:
        session = self._session()
        session._page.go_back = AsyncMock(return_value=None)
        session._page.go_forward = AsyncMock(return_value=None)
        with self.assertRaises(bt.BrowserToolError):
            await session.back()
        with self.assertRaises(bt.BrowserToolError):
            await session.forward()

    async def test_the_header_says_where_the_view_is(self) -> None:
        session = self._session()
        session._page.evaluate = AsyncMock(return_value=[1600, 800, 8000])

        view = await session.look()

        self.assertIn("- Scroll: 22% down; about 2 screens above, about 7 screens below", view)

    async def test_the_header_leaves_out_the_line_when_it_cannot_be_measured(self) -> None:
        session = self._session()
        session._page.evaluate = AsyncMock(side_effect=RuntimeError("gone"))

        view = await session.look()

        self.assertNotIn("- Scroll:", view)
        self.assertIn("- Page URL:", view)

    async def test_press_sends_an_allowed_key_to_the_page_or_target(self) -> None:
        session = self._session()
        session._page.keyboard = MagicMock(press=AsyncMock())
        locator = MagicMock(press=AsyncMock())
        session._page.locator = MagicMock(return_value=locator)

        await session.press("Escape")
        await session.press("ArrowDown", target="e3")

        session._page.keyboard.press.assert_awaited_once_with("Escape")
        locator.press.assert_awaited_once_with("ArrowDown")

    async def test_press_refuses_keys_outside_the_list(self) -> None:
        session = self._session()
        session._page.keyboard = MagicMock(press=AsyncMock())
        for key in ("Control+s", "Meta+p", "F12", "a"):
            with self.assertRaises(bt.BrowserToolError):
                await session.press(key)
        session._page.keyboard.press.assert_not_awaited()

    async def test_wait_for_requires_exactly_one_condition(self) -> None:
        session = self._session()
        for kwargs in ({}, {"time_seconds": 1, "text": "a"}):
            with self.assertRaises(bt.BrowserToolError):
                await session.wait_for(**kwargs)

    async def test_idle_timer_closes_a_warm_browser(self) -> None:
        session = self._session(browser_idle_shutdown_seconds=0.01)
        context = session._context
        context.close = AsyncMock()
        session._runtime.persist_storage_state = AsyncMock()
        session._runtime.close = AsyncMock()

        session.schedule_idle_shutdown()
        idle_task = session._idle_task
        self.assertIsNotNone(idle_task)
        await asyncio.wait_for(idle_task, timeout=1)

        self.assertFalse(session.started)
        context.close.assert_awaited_once()
        session._runtime.persist_storage_state.assert_awaited_once_with(context)
        session._runtime.close.assert_awaited_once()


class PointerAcrossPagesTests(unittest.IsolatedAsyncioTestCase):
    async def _run(self, url_after: str) -> bt.BrowserSession:
        session = bt.BrowserSession(normalize_config({"browser_screenshots": True}))
        session._page = MagicMock()
        session._page.is_closed.return_value = False
        session._page.url = "https://example.com/search"
        session._cursor = (100.0, 200.0)

        async def click(**_kwargs):
            session._page.url = url_after
            return "view"

        session.click = click
        session.screenshot = AsyncMock(return_value=None)
        with patch.object(bt, "acquire_session", AsyncMock(return_value=session)):
            await bt.call_tool_view("click", session._config, target="e1")
        return session

    async def test_a_click_that_opens_another_page_clears_the_pointer(self) -> None:
        session = await self._run("https://example.com/result")
        self.assertIsNone(session._cursor)

    async def test_a_click_that_stays_on_the_page_keeps_it(self) -> None:
        session = await self._run("https://example.com/search#section")
        self.assertEqual(session._cursor, (100.0, 200.0))


class HeadingNameTests(unittest.TestCase):
    def test_a_heading_wrapping_a_link_is_named_after_it(self) -> None:
        snapshot = (
            "- heading [level=2] [ref=e326]:\n"
            '  - link "Task groups" [ref=e327] [cursor=pointer]:\n'
            '    - /url: "#id6"\n'
            "- paragraph [ref=e328]: Task groups combine"
        )
        named = bt.name_headings(snapshot)
        self.assertIn('- heading "Task groups" [level=2] [ref=e326]:', named)
        self.assertIn('  - link "Task groups" [ref=e327]', named)
        self.assertIn("Found 1 matches", bt.filter_snapshot(named, 'heading "Task groups'))

    def test_named_headings_and_quotes_are_kept(self) -> None:
        snapshot = (
            '- heading "Already named" [level=2] [ref=e1]\n'
            "- heading [level=3] [ref=e2]:\n"
            '  - text: Say "hi"\n'
            "  - generic [ref=e3]: now"
        )
        named = bt.name_headings(snapshot)
        self.assertIn('- heading "Already named" [level=2] [ref=e1]', named)
        self.assertIn('- heading "Say \\"hi\\" now" [level=3] [ref=e2]:', named)

    def test_a_heading_with_no_text_inside_stays_as_it_is(self) -> None:
        snapshot = "- heading [level=2] [ref=e1]:\n  - img [ref=e2]"
        self.assertEqual(bt.name_headings(snapshot), snapshot)


class ScrollLineTests(unittest.TestCase):
    def test_a_page_that_fits_says_so(self) -> None:
        self.assertEqual(bt.describe_scroll(0, 800, 820), "- Scroll: the whole page is in view")

    def test_top_and_bottom(self) -> None:
        self.assertEqual(
            bt.describe_scroll(0, 800, 4000), "- Scroll: top of the page; about 4 screens below"
        )
        self.assertEqual(
            bt.describe_scroll(3200, 800, 4000), "- Scroll: bottom of the page; about 4 screens above"
        )

    def test_within_a_percent_of_the_end_counts_as_the_end(self) -> None:
        self.assertEqual(
            bt.describe_scroll(14_150, 720, 15_000),
            "- Scroll: bottom of the page; about 20 screens above",
        )

    def test_less_than_a_screen_and_singular(self) -> None:
        self.assertEqual(
            bt.describe_scroll(400, 800, 2000),
            "- Scroll: 33% down; less than a screen above, about 1 screen below",
        )


class ScreenshotSettingTests(unittest.TestCase):
    def test_either_setting_takes_pictures(self) -> None:
        self.assertFalse(bt.screenshots_wanted(normalize_config()))
        self.assertTrue(bt.screenshots_wanted(normalize_config({"browser_screenshots": True})))
        self.assertTrue(
            bt.screenshots_wanted(normalize_config({"browser_screenshots_for_model": True}))
        )

    def test_model_screenshots_are_off_by_default(self) -> None:
        self.assertFalse(normalize_config()["browser_screenshots_for_model"])

    def test_the_models_picture_width_is_a_setting(self) -> None:
        from tinysearch.services.tinysearch_config_service import load_tinysearch_config

        self.assertEqual(normalize_config()["browser_screenshots_for_model_width"], 1280)
        self.assertEqual(
            normalize_config({"browser_screenshots_for_model_width": "640"})["browser_screenshots_for_model_width"],
            640,
        )
        with patch.dict(os.environ, {"TINYSEARCH_BROWSER_SCREENSHOTS_FOR_MODEL_WIDTH": "768"}):
            self.assertEqual(load_tinysearch_config()["browser_screenshots_for_model_width"], 768)

    def test_the_models_picture_has_a_floor(self) -> None:
        self.assertEqual(
            normalize_config({"browser_screenshots_for_model_width": 320})["browser_screenshots_for_model_width"],
            320,
        )
        for width in (319, 0, -1):
            with self.subTest(width=width), self.assertRaises(ValueError):
                normalize_config({"browser_screenshots_for_model_width": width})

    def test_the_models_picture_keeps_the_captures_shape_and_never_grows(self) -> None:
        self.assertEqual(bt.model_screenshot_size(1280, 720, 640), (640, 360))
        self.assertEqual(bt.model_screenshot_size(1280, 720, 1000), (1000, 562))
        self.assertIsNone(bt.model_screenshot_size(1280, 720, 1280))
        self.assertIsNone(bt.model_screenshot_size(1280, 720, 1920))
        self.assertIsNone(bt.model_screenshot_size(1280, 720, 0))

    def test_the_pointer_moves_with_the_picture(self) -> None:
        self.assertEqual(
            bt.scale_cursor({"x": 224, "y": 199, "pressed": True}, 0.5),
            {"x": 112, "y": 100, "pressed": True},
        )
        self.assertIsNone(bt.scale_cursor(None, 0.5))


class ResolveActArgumentsTests(unittest.TestCase):
    def test_every_folded_action_is_routable(self) -> None:
        self.assertEqual(set(bt.ACT_ACTIONS), set(bt.TOOL_NAMES) - {"navigate"})

    def test_view_arguments_reach_every_action_that_returns_a_view(self) -> None:
        for action in (
            "look", "click", "type", "select", "hover", "scroll", "press",
            "back", "forward", "wait_for", "tabs",
        ):
            accepted, _ = bt._ACT_PARAMETERS[action]
            self.assertLessEqual(set(bt.VIEW_ARGUMENTS), set(accepted), action)

    def test_new_actions_check_their_required_arguments(self) -> None:
        with self.assertRaises(bt.BrowserToolError):
            bt.resolve_act_arguments("select", {"target": "e1", "text": ""})
        with self.assertRaises(bt.BrowserToolError):
            bt.resolve_act_arguments("press", {"key": ""})
        self.assertEqual(bt.resolve_act_arguments("scroll", {"direction": "", "target": ""}), {})
        self.assertEqual(
            bt.resolve_act_arguments("press", {"key": "Escape", "text": "x"}), {"key": "Escape"}
        )

    def test_unknown_action_is_rejected(self) -> None:
        with self.assertRaises(bt.BrowserToolError):
            bt.resolve_act_arguments("evaluate", {})

    def test_arguments_for_other_actions_are_dropped(self) -> None:
        """A stray argument should not fail a call it does not apply to."""
        resolved = bt.resolve_act_arguments("click", {"target": "e1", "time_seconds": 2})
        self.assertEqual(resolved, {"target": "e1"})

    def test_missing_required_argument_names_itself(self) -> None:
        with self.assertRaises(bt.BrowserToolError) as raised:
            bt.resolve_act_arguments("click", {"target": ""})
        self.assertIn("requires target", str(raised.exception))

        with self.assertRaises(bt.BrowserToolError) as raised:
            bt.resolve_act_arguments("type", {"target": "e1", "text": ""})
        self.assertIn("requires text", str(raised.exception))

    def test_empty_and_zero_sentinels_mean_absent(self) -> None:
        self.assertEqual(bt.resolve_act_arguments("look", {"depth": 0, "find": ""}), {})
        self.assertEqual(bt.resolve_act_arguments("wait_for", {"time_seconds": 0.0}), {})

    def test_false_is_a_real_boolean_not_an_absent_value(self) -> None:
        resolved = bt.resolve_act_arguments("type", {"target": "e1", "text": "x", "submit": False})
        self.assertIs(resolved["submit"], False)

    def test_tab_index_zero_is_preserved(self) -> None:
        """Tab 0 is a valid target, so zero cannot mean 'absent' here."""
        resolved = bt.resolve_act_arguments("tabs", {"action": "select", "index": 0})
        self.assertEqual(resolved, {"action": "select", "index": 0})

    def test_close_takes_no_arguments(self) -> None:
        self.assertEqual(bt.resolve_act_arguments("close", {"target": "e1"}), {})


class CallToolTests(unittest.IsolatedAsyncioTestCase):
    async def test_unknown_tool_is_rejected(self) -> None:
        with self.assertRaises(bt.BrowserToolError):
            await bt.call_tool("evaluate", normalize_config())

    async def test_response_is_capped_using_config(self) -> None:
        session = MagicMock()
        session.navigate = AsyncMock(return_value="z" * 900)
        config = normalize_config({"browser_response_char_budget": 50})
        with patch.object(bt, "get_session", return_value=session):
            result = await bt.call_tool("navigate", config, url="https://example.com")
        self.assertIn("showing the first 50 of 900", result)

    async def test_screenshots_are_taken_only_when_configured_and_never_after_close(self) -> None:
        session = MagicMock()
        session.look = AsyncMock(return_value="page")
        session.close_browser = AsyncMock(return_value="closed")
        shot = bt.Screenshot(b"jpeg", 1280, 720)
        session.screenshot = AsyncMock(return_value=shot)
        with patch.object(bt, "get_session", return_value=session):
            off = await bt.call_tool_view("look", normalize_config())
            on = await bt.call_tool_view("look", normalize_config({"browser_screenshots": "on"}))
            closed = await bt.call_tool_view("close", normalize_config({"browser_screenshots": True}))
        self.assertIsNone(off.screenshot)
        self.assertIs(on.screenshot, shot)
        self.assertIsNone(closed.screenshot)
        self.assertEqual(session.screenshot.await_count, 1)

    async def _view(self, config: dict, model_shot: bt.Screenshot | None = "same") -> tuple:
        session = MagicMock()
        session.look = AsyncMock(return_value="page")
        shot = bt.Screenshot(b"jpeg", 1280, 720)
        session.screenshot = AsyncMock(return_value=shot)
        session.model_screenshot = AsyncMock(return_value=shot if model_shot == "same" else model_shot)
        with patch.object(bt, "get_session", return_value=session):
            view = await bt.call_tool_view("look", normalize_config(config))
        return view, shot, session

    async def test_for_the_model_alone_there_is_no_picture_for_the_person(self) -> None:
        small = bt.Screenshot(b"small", 640, 360)
        view, _shot, session = await self._view(
            {"browser_screenshots_for_model": True, "browser_screenshots_for_model_width": 640}, small
        )
        self.assertIsNone(view.screenshot)
        self.assertIs(view.model_screenshot, small)
        self.assertEqual(session.model_screenshot.await_args.args[1], 640)

    async def test_with_both_on_the_view_carries_both_pictures(self) -> None:
        small = bt.Screenshot(b"small", 640, 360)
        view, shot, _session = await self._view(
            {"browser_screenshots": True, "browser_screenshots_for_model": True,
             "browser_screenshots_for_model_width": 640}, small
        )
        self.assertIs(view.screenshot, shot)
        self.assertIs(view.model_screenshot, small)

    async def test_without_the_model_setting_no_copy_is_made(self) -> None:
        view, shot, session = await self._view({"browser_screenshots": True})
        self.assertIs(view.screenshot, shot)
        self.assertIsNone(view.model_screenshot)
        session.model_screenshot.assert_not_awaited()

    async def test_a_failed_copy_leaves_the_model_without_a_picture_not_the_action_failed(self) -> None:
        view, shot, _session = await self._view(
            {"browser_screenshots": True, "browser_screenshots_for_model": True,
             "browser_screenshots_for_model_width": 640}, None
        )
        self.assertEqual(view.text, "page")
        self.assertIs(view.screenshot, shot)
        self.assertIsNone(view.model_screenshot)

    async def test_a_scaling_error_is_no_picture(self) -> None:
        session = bt.BrowserSession(normalize_config())
        session._scale = AsyncMock(side_effect=RuntimeError("canvas"))
        shot = bt.Screenshot(b"jpeg", 1280, 720, {"x": 10, "y": 20, "pressed": True})
        self.assertIsNone(await session.model_screenshot(shot, 640))
        self.assertIs(await session.model_screenshot(shot, 1280), shot)

    async def test_the_copy_is_scaled_with_its_pointer(self) -> None:
        session = bt.BrowserSession(normalize_config())
        session._scale = AsyncMock(return_value=b"small")
        shot = bt.Screenshot(b"jpeg", 1280, 720, {"x": 640, "y": 360, "pressed": True})
        small = await session.model_screenshot(shot, 320)
        session._scale.assert_awaited_once_with(b"jpeg", 320, 180)
        self.assertEqual(small, bt.Screenshot(b"small", 320, 180, {"x": 160, "y": 90, "pressed": True}))

    def test_the_cursor_tip_sits_on_the_point_and_dips_when_pressed(self) -> None:
        resting = bt.cursor_style(100, 50, pressed=False)
        pressed = bt.cursor_style(100, 50, pressed=True)
        self.assertIn(":root::after", resting)
        self.assertIn("pointer-events: none", resting)
        # The tip is 7.5px in and 4.5px down in the 45px drawing.
        self.assertIn("left: 92.5px", resting)
        self.assertIn("top: 45.5px", resting)
        self.assertIn("width: 45.0px", resting)
        # Pressed: 88% around the tip, so the tip stays on the point.
        self.assertIn("width: 39.6px", pressed)
        self.assertIn("left: 93.4px", pressed)
        self.assertIn("top: 46.0px", pressed)
        self.assertEqual(pressed.count("data:image/svg+xml"), 1, "a dip, never a ring")
        self.assertNotIn("<", pressed, "the SVG is escaped for a CSS url()")


class CursorTests(unittest.IsolatedAsyncioTestCase):
    """Where the cursor is drawn: set by click and type, kept like a real pointer."""

    def _session(self) -> tuple[bt.BrowserSession, MagicMock]:
        session = bt.BrowserSession(normalize_config())
        page = MagicMock()
        page.is_closed.return_value = False
        page.viewport_size = {"width": 1280, "height": 720}
        page.screenshot = AsyncMock(return_value=b"jpeg")
        page.goto = AsyncMock()
        locator = MagicMock()
        locator.scroll_into_view_if_needed = AsyncMock()
        locator.bounding_box = AsyncMock(return_value={"x": 100, "y": 200, "width": 40, "height": 20})
        locator.click = AsyncMock()
        locator.fill = AsyncMock()
        page.locator.return_value = locator
        session._page = page
        session.page = AsyncMock(return_value=page)
        session._observation = AsyncMock(return_value="view")
        return session, page

    async def test_a_click_puts_the_pressed_cursor_on_the_middle_of_its_target(self) -> None:
        session, page = self._session()
        session.aiming = True
        await session.click("e1")
        shot = await session.screenshot()
        self.assertEqual(shot.cursor, {"x": 120, "y": 210, "pressed": True})
        self.assertEqual((shot.width, shot.height), (1280, 720))
        self.assertIn("left: 113.4px", page.screenshot.call_args.kwargs["style"])

        # The next picture keeps the pointer where it was, no longer pressing.
        again = await session.screenshot()
        self.assertEqual(again.cursor, {"x": 120, "y": 210, "pressed": False})

    async def test_typing_points_at_the_field_too(self) -> None:
        session, _ = self._session()
        session.aiming = True
        await session.type("e2", "hello")
        self.assertEqual((await session.screenshot()).cursor["pressed"], True)

    async def test_navigating_clears_the_cursor(self) -> None:
        session, page = self._session()
        session.aiming = True
        await session.click("e1")
        await session.navigate("https://example.com")
        shot = await session.screenshot()
        self.assertIsNone(shot.cursor)
        self.assertIsNone(page.screenshot.call_args.kwargs["style"])

    async def test_without_screenshots_nothing_is_measured(self) -> None:
        session, page = self._session()
        await session.click("e1")
        page.locator.return_value.bounding_box.assert_not_awaited()
        page.locator.return_value.scroll_into_view_if_needed.assert_not_awaited()

    async def test_an_element_that_cannot_be_measured_still_gets_clicked(self) -> None:
        session, page = self._session()
        session.aiming = True
        page.locator.return_value.bounding_box = AsyncMock(side_effect=TimeoutError("gone"))
        await session.click("e1")
        page.locator.return_value.click.assert_awaited_once()
        self.assertIsNone((await session.screenshot()).cursor)

    async def test_a_cursor_off_screen_is_not_drawn(self) -> None:
        session, page = self._session()
        session._cursor = (5000, 10)
        self.assertIsNone((await session.screenshot()).cursor)


class _Connection:
    """Stands in for an MCP client session: hashable, weak-referenceable."""


class SessionOwnershipTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self.addCleanup(bt._sessions.clear)
        self.addCleanup(bt._live.clear)
        self.addCleanup(bt._shared_sessions.clear)
        bt._sessions.clear()
        bt._live.clear()
        bt._shared_sessions.clear()

    def test_each_connection_gets_its_own_browser(self) -> None:
        config = normalize_config()
        alice, bob = _Connection(), _Connection()
        self.assertIs(bt.get_session(config, alice), bt.get_session(config, alice))
        self.assertIsNot(bt.get_session(config, alice), bt.get_session(config, bob))
        self.assertIsNot(bt.get_session(config, alice), bt.get_session(config))

    def test_each_caller_on_one_connection_gets_their_own_browser(self) -> None:
        config = normalize_config()
        connection = _Connection()
        alice = bt.get_session(config, connection, "alice")
        self.assertIs(alice, bt.get_session(config, connection, "alice"))
        self.assertIsNot(alice, bt.get_session(config, connection, "bob"))
        self.assertEqual(len(bt._all_sessions()), 2)

    def test_direct_api_use_keeps_one_shared_session(self) -> None:
        config = normalize_config()
        self.assertIs(bt.get_session(config), bt.get_session(config))

    async def test_a_new_caller_waits_for_a_slot_and_gets_it_when_one_frees(self) -> None:
        config = normalize_config({"browser_max_sessions": 1, "browser_session_wait_seconds": 5})
        first, second = _Connection(), _Connection()
        holder = await bt.acquire_session(config, first)
        waiting = asyncio.create_task(bt.acquire_session(config, second))
        await asyncio.sleep(0.1)
        self.assertFalse(waiting.done())
        bt._live.discard(holder)  # what close() does when the browser shuts
        session = await asyncio.wait_for(waiting, timeout=2)
        self.assertIs(session, bt.get_session(config, second))
        self.assertTrue(session.holds_slot)

    async def test_a_waiter_gives_up_after_the_wait(self) -> None:
        config = normalize_config({"browser_max_sessions": 1, "browser_session_wait_seconds": 0.3})
        await bt.acquire_session(config, _Connection())
        started = asyncio.get_running_loop().time()
        with self.assertRaises(bt.BrowserToolError) as raised:
            await bt.acquire_session(config, _Connection())
        self.assertGreaterEqual(asyncio.get_running_loop().time() - started, 0.25)
        self.assertIn("stayed in use for 0.3s", str(raised.exception))

    async def test_zero_wait_refuses_at_once(self) -> None:
        config = normalize_config({"browser_max_sessions": 1, "browser_session_wait_seconds": 0})
        await bt.acquire_session(config, _Connection())
        with self.assertRaises(bt.BrowserToolError):
            await bt.acquire_session(config, _Connection())

    async def test_the_slot_holder_never_waits_for_itself(self) -> None:
        config = normalize_config({"browser_max_sessions": 1, "browser_session_wait_seconds": 0})
        connection = _Connection()
        first = await bt.acquire_session(config, connection)
        self.assertIs(await bt.acquire_session(config, connection), first)

    async def test_closing_a_browser_releases_its_slot(self) -> None:
        config = normalize_config({"browser_max_sessions": 1})
        session = await bt.acquire_session(config, _Connection())
        session._runtime = MagicMock(persist_storage_state=AsyncMock(), close=AsyncMock())
        await session.close()
        self.assertFalse(session.holds_slot)

    async def test_a_call_that_leaves_nothing_open_returns_its_slot(self) -> None:
        config = normalize_config({"browser_max_sessions": 1, "browser_session_wait_seconds": 0})
        connection = _Connection()
        await bt.call_tool("close", config, owner=connection)  # "Browser is not open."
        self.assertFalse(bt.get_session(config, connection).holds_slot)
        await bt.acquire_session(config, _Connection())

    def test_config_rejects_a_negative_wait(self) -> None:
        with self.assertRaises(ValueError):
            normalize_config({"browser_session_wait_seconds": -1})

    def test_a_connection_that_goes_away_drops_its_entry(self) -> None:
        connection = _Connection()
        bt.get_session(normalize_config(), connection)
        del connection
        self.assertEqual(len(bt._sessions), 0)

    async def test_an_open_browser_outlives_its_connection_until_it_closes(self) -> None:
        config = normalize_config({"browser_max_sessions": 1, "browser_session_wait_seconds": 0})
        connection = _Connection()
        session = await bt.acquire_session(config, connection)
        del connection
        self.assertEqual(len(bt._sessions), 0)
        with self.assertRaises(bt.BrowserToolError):  # still counts
            await bt.acquire_session(config, _Connection())
        session.close = AsyncMock()
        await bt.shutdown_session()
        session.close.assert_awaited_once()  # and is still closed at shutdown

    async def test_shutdown_closes_every_browser(self) -> None:
        config = normalize_config()
        keep = [_Connection(), _Connection()]
        sessions = [bt.get_session(config, c) for c in keep] + [bt.get_session(config)]
        for session in sessions:
            session.close = AsyncMock()
        await bt.shutdown_session()
        for session in sessions:
            session.close.assert_awaited_once()
        self.assertEqual(len(bt._sessions), 0)
        self.assertEqual(bt._shared_sessions, {})

    async def test_call_tool_routes_to_the_callers_session(self) -> None:
        connection = _Connection()
        session = MagicMock()
        session.look = AsyncMock(return_value="ok")
        with patch.object(bt, "acquire_session", AsyncMock(return_value=session)) as acquire:
            await bt.call_tool("look", normalize_config(), owner=connection)
        self.assertIs(acquire.call_args.args[1], connection)

    def test_config_rejects_a_nonpositive_limit(self) -> None:
        with self.assertRaises(ValueError):
            normalize_config({"browser_max_sessions": 0})


class ToolRegistrationTests(unittest.TestCase):
    def setUp(self) -> None:
        from tinysearch.servers import mcp_server

        self.mcp_server = mcp_server
        self._original = dict(mcp_server.mcp._tool_manager._tools)

    def tearDown(self) -> None:
        self.mcp_server.mcp._tool_manager._tools = dict(self._original)

    def _names(self) -> set[str]:
        return set(self.mcp_server.mcp._tool_manager._tools)

    def test_browser_ships_as_two_tools_not_seven(self) -> None:
        """MCP cannot group tools, so six lifecycle actions fold into browser_act."""
        self.assertEqual(
            {n for n in self._names() if n.startswith("browser_")},
            {"browser_navigate", "browser_act"},
        )

    def test_disabling_removes_them_from_the_schema(self) -> None:
        with patch.object(
            self.mcp_server, "load_tinysearch_config", return_value={"browser_backend": "off"}
        ):
            removed = self.mcp_server.unregister_browser_tools_if_disabled()

        self.assertEqual(len(removed), 2)
        self.assertFalse({n for n in self._names() if n.startswith("browser_")})
        self.assertLessEqual({"search", "scrape_urls", "get_current_datetime"}, self._names())

    def test_enabled_backend_removes_nothing(self) -> None:
        with patch.object(
            self.mcp_server, "load_tinysearch_config", return_value={"browser_backend": "playwright"}
        ):
            self.assertEqual(self.mcp_server.unregister_browser_tools_if_disabled(), [])



class StorageStateTests(unittest.TestCase):
    """Saved cookies and local storage: never loaded into another caller's browser."""

    def setUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmpdir.cleanup)
        self.state = Path(self._tmpdir.name) / "state.json"
        self.config = normalize_config({"browser_storage_state_path": str(self.state)})

    def test_a_server_that_does_not_tell_callers_apart_keeps_the_one_file(self) -> None:
        with patch.dict(os.environ, SINGLE):
            for principal in (None, LOCAL_PRINCIPAL, "alice"):
                self.assertEqual(storage_state_for(self.config, principal), self.state)
            self.assertEqual(PlaywrightRuntime(self.config).storage_state_path(), self.state)

    def test_each_caller_has_their_own_file_and_shared_browsers_have_none(self) -> None:
        with patch.dict(os.environ, TRUSTED):
            alice = storage_state_for(self.config, "alice")
            bob = storage_state_for(self.config, "bob")
            self.assertNotEqual(alice, bob)
            self.assertEqual(alice, storage_state_for(self.config, "alice"), "stable across calls")
            self.assertEqual(alice.parent, self.state.parent)
            self.assertNotIn("alice", alice.name, "file names reveal no one")
            self.assertIsNone(storage_state_for(self.config, None), "a caller with no identity")
            self.assertEqual(storage_state_for(self.config, LOCAL_PRINCIPAL), self.state)
            # The page fetcher's browser serves every caller, so it loads no one's cookies.
            self.assertIsNone(PlaywrightRuntime(self.config).storage_state_path())
            self.assertEqual(bt.BrowserSession(self.config, principal="bob")._runtime.storage_state_path(), bob)

    def test_nothing_is_saved_when_no_path_is_configured(self) -> None:
        with patch.dict(os.environ, TRUSTED):
            self.assertIsNone(storage_state_for(normalize_config(), "alice"))


if __name__ == "__main__":
    unittest.main()


class McpAdapterOwnershipTests(unittest.IsolatedAsyncioTestCase):
    async def test_browser_tools_are_keyed_by_the_calling_connection(self) -> None:
        from tinysearch.servers import mcp_server

        connection = _Connection()
        context = MagicMock()
        context.request_context.session = connection
        with patch.object(mcp_server.mcp, "get_context", return_value=context), \
                patch("tinysearch.services.browser_tool_service.call_tool_view",
                      AsyncMock(return_value=bt.BrowserView("ok"))) as call:
            await mcp_server._browser("look")
        self.assertIs(call.call_args.kwargs["owner"], connection)

    async def test_a_screenshot_rides_along_for_the_user_only(self) -> None:
        from tinysearch.servers import mcp_server

        with patch("tinysearch.services.browser_tool_service.call_tool_view",
                   AsyncMock(return_value=bt.BrowserView("- Page URL: x", bt.Screenshot(
                       b"\xff\xd8jpeg", 1280, 720, {"x": 5, "y": 6, "pressed": True})))):
            result = await mcp_server._browser("look")
        text, image = result.content
        self.assertEqual(text.text, "- Page URL: x")
        self.assertEqual(image.mimeType, "image/jpeg")
        self.assertEqual(image.annotations.audience, ["user"])
        self.assertEqual(result.structuredContent, {"result": "- Page URL: x"})
        self.assertEqual(image.meta, {"tinysearch/screenshot": {
            "width": 1280, "height": 720, "cursor": {"x": 5, "y": 6, "pressed": True}}})

    async def _images(self, view: bt.BrowserView) -> list:
        from tinysearch.servers import mcp_server

        with patch("tinysearch.services.browser_tool_service.call_tool_view",
                   AsyncMock(return_value=view)):
            result = await mcp_server._browser("look")
        return result.content[1:]

    async def test_a_picture_for_the_model_alone_is_marked_for_both(self) -> None:
        small = bt.Screenshot(b"\xff\xd8small", 640, 360, {"x": 3, "y": 4, "pressed": False})
        (image,) = await self._images(bt.BrowserView("x", None, small))
        self.assertEqual(image.annotations.audience, ["user", "assistant"])
        self.assertEqual(image.meta["tinysearch/screenshot"],
                         {"width": 640, "height": 360, "cursor": {"x": 3, "y": 4, "pressed": False}})

    async def test_with_both_on_the_person_and_the_model_get_their_own_picture(self) -> None:
        full = bt.Screenshot(b"\xff\xd8full", 1280, 720, None)
        small = bt.Screenshot(b"\xff\xd8small", 640, 360, None)
        user, model = await self._images(bt.BrowserView("x", full, small))
        self.assertEqual(user.annotations.audience, ["user"])
        self.assertEqual(user.meta["tinysearch/screenshot"]["width"], 1280)
        self.assertEqual(model.annotations.audience, ["assistant"])
        self.assertEqual(model.meta["tinysearch/screenshot"]["width"], 640)

    async def test_a_full_size_picture_for_both_is_sent_once(self) -> None:
        full = bt.Screenshot(b"\xff\xd8full", 1280, 720, None)
        (image,) = await self._images(bt.BrowserView("x", full, full))
        self.assertEqual(image.annotations.audience, ["user", "assistant"])

    async def test_when_the_models_copy_fails_the_person_still_gets_theirs(self) -> None:
        full = bt.Screenshot(b"\xff\xd8full", 1280, 720, None)
        (image,) = await self._images(bt.BrowserView("x", full, None))
        self.assertEqual(image.annotations.audience, ["user"])

    async def test_without_a_screenshot_it_is_text_alone(self) -> None:
        from tinysearch.servers import mcp_server

        with patch("tinysearch.services.browser_tool_service.call_tool_view",
                   AsyncMock(return_value=bt.BrowserView("ok"))):
            result = await mcp_server._browser("look")
        self.assertEqual([c.type for c in result.content], ["text"])

    def test_outside_a_request_the_shared_session_is_used(self) -> None:
        from tinysearch.servers import mcp_server

        self.assertIsNone(mcp_server._client_connection())


class PageMovesOnTests(unittest.IsolatedAsyncioTestCase):
    async def test_a_url_that_downloads_a_file_points_to_scrape_urls(self) -> None:
        from tinysearch.services.browser_tool_service import BrowserToolError, _goto

        class Page:
            async def goto(self, url: str, wait_until: str) -> None:
                raise RuntimeError("Page.goto: Download is starting")

        with self.assertRaisesRegex(BrowserToolError, "file to download, not a page; scrape_urls"):
            await _goto(Page(), "https://example.com/report.pdf")

    async def test_a_page_that_moves_on_mid_scroll_ends_the_scroll(self) -> None:
        from tinysearch.services.browser_tool_service import _scroll_position

        class Page:
            async def evaluate(self, expression: str) -> None:
                raise RuntimeError("Page.evaluate: Execution context was destroyed, most likely because of a navigation")

        self.assertIsNone(await _scroll_position(Page()))

    async def test_other_scroll_errors_are_reported(self) -> None:
        from tinysearch.services.browser_tool_service import _scroll_position

        class Page:
            async def evaluate(self, expression: str) -> None:
                raise RuntimeError("Target closed")

        with self.assertRaises(RuntimeError):
            await _scroll_position(Page())


def _jpeg_size(data: bytes) -> tuple[int, int]:
    """Width and height from a JPEG's start-of-frame marker."""
    i = 2
    while i < len(data):
        marker, length = data[i + 1], int.from_bytes(data[i + 2:i + 4], "big")
        if marker in (0xC0, 0xC1, 0xC2):
            return int.from_bytes(data[i + 7:i + 9], "big"), int.from_bytes(data[i + 5:i + 7], "big")
        i += 2 + length
    raise ValueError("no start-of-frame marker")


def _browser_installed(name: str) -> bool:
    try:
        from playwright.sync_api import sync_playwright

        with sync_playwright() as playwright:
            return Path(getattr(playwright, name).executable_path).exists()
    except Exception:
        return False


_PAGE = "<body style='margin:0;background:#fff'><h1 style='font:48px sans-serif'>Scaled</h1><button>Go</button></body>"


@unittest.skipUnless(_browser_installed("chromium"), "Playwright's Chromium is not installed")
class ModelScreenshotInBrowserTests(unittest.IsolatedAsyncioTestCase):
    async def test_the_models_copy_is_a_smaller_jpeg_made_out_of_sight(self) -> None:
        session = bt.BrowserSession(normalize_config({"browser_url": ""}))
        try:
            page = await session.page()
            await page.set_content(_PAGE)
            shot = await session.screenshot()
            self.assertEqual(_jpeg_size(shot.data), (1280, 720))
            small = await session.model_screenshot(shot, 640)
            self.assertEqual((small.width, small.height), (640, 360))
            self.assertEqual(_jpeg_size(small.data), (640, 360))
            # A second picture reuses the scaling page.
            scaler = session._scaler
            again = await session.model_screenshot(shot, 400)
            self.assertEqual(_jpeg_size(again.data), (400, 225))
            self.assertIs(session._scaler, scaler)
            # The scaling page is in a context of its own: no extra tab.
            self.assertIn("Open tabs:\n0: about:blank", await session.tabs("list"))
            self.assertNotIn("1:", await session.tabs("list"))
            self.assertIsNot(scaler.context, session._context)
        finally:
            await session.close()
        self.assertIsNone(session._scaler)


@unittest.skipUnless(_browser_installed("firefox"), "Playwright's Firefox is not installed")
class ModelScreenshotInFirefoxTests(unittest.IsolatedAsyncioTestCase):
    async def test_the_scaling_runs_in_firefox_too(self) -> None:
        from playwright.async_api import async_playwright

        async with async_playwright() as playwright:
            try:
                browser = await playwright.firefox.launch(headless=True)
            except Exception as exc:
                self.skipTest(f"Playwright's Firefox does not start here: {str(exc).splitlines()[0]}")
            try:
                page = await browser.new_page(viewport={"width": 1280, "height": 720})
                await page.set_content(_PAGE)
                data = await page.screenshot(type="jpeg", quality=55, scale="css")
                session = bt.BrowserSession(normalize_config())
                session._page = page
                small = await session.model_screenshot(bt.Screenshot(data, 1280, 720), 512)
                await session._close_scaler()
            finally:
                await browser.close()
        self.assertEqual(_jpeg_size(small.data), (512, 288))
