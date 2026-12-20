from __future__ import annotations

import importlib.util
import json
import sys
import unittest
from pathlib import Path

_SCRIPT = Path(__file__).resolve().parent.parent / "benchmarks" / "screenshot_resolution.py"


def _load_script():
    spec = importlib.util.spec_from_file_location("benchmark_screenshot_resolution", _SCRIPT)
    module = importlib.util.module_from_spec(spec)
    sys.modules["benchmark_screenshot_resolution"] = module
    spec.loader.exec_module(module)
    return module


sr = _load_script()


class GradingTests(unittest.TestCase):
    def test_answers_compare_on_letters_and_digits(self) -> None:
        self.assertTrue(sr.grade("1947", mode="image", accepted=["1,947"]))
        self.assertTrue(sr.grade("Answer: R4T-8KZM.", mode="image", accepted=["R4T-8KZM"]))
        self.assertTrue(sr.grade('"Accept all"', mode="image", accepted=["Accept all"]))
        self.assertTrue(sr.grade("**Yes**\nThe dialog covers it.", mode="image", accepted=["yes"]))
        self.assertFalse(sr.grade("Not sure", mode="image", accepted=["no"]))
        self.assertFalse(sr.grade("", mode="image", accepted=["no"]))

    def test_a_ref_answer_must_be_the_exact_ref(self) -> None:
        self.assertTrue(sr.grade("e12", mode="ref", accepted=["e12"]))
        self.assertTrue(sr.grade("ref=f1e12", mode="ref", accepted=["f1e12"]))
        self.assertFalse(sr.grade("e1", mode="ref", accepted=["e12"]))
        self.assertFalse(sr.grade("e12", mode="ref", accepted=["f1e12"]))

    def test_refs_are_found_by_accessible_name(self) -> None:
        view = '- button "Option B" [ref=f2e7]\n- button "Option BB" [ref=f2e8]'
        self.assertEqual(sr.ref_of(view, "Option B"), "f2e7")
        with self.assertRaises(LookupError):
            sr.ref_of(view, "Option C")


class VariantTests(unittest.TestCase):
    def test_full_width_is_sent_once_as_taken(self) -> None:
        self.assertEqual(
            sr._variants([1280, 640], [55, 80]),
            [(1280, 55), (640, 55), (640, 80)],
        )


def _row(width: int, quality: int, **accuracy: float) -> dict:
    return {"width": width, "quality": quality, "accuracy": accuracy}


class VerdictTests(unittest.TestCase):
    def test_the_narrowest_width_before_the_first_drop(self) -> None:
        rows = [
            _row(1280, 55, small_text=100, charts=90),
            _row(960, 80, small_text=100, charts=90),
            _row(640, 80, small_text=99, charts=89),
            _row(512, 80, small_text=90, charts=90),
            _row(384, 80, small_text=100, charts=90),
        ]
        # 384 passes again, but 512 failed first: the verdict stops at 640.
        self.assertEqual(sr.verdict(rows, 2.0), {"80": 640})

    def test_no_narrower_width_passing_is_full_width(self) -> None:
        rows = [_row(1280, 55, pointer=100), _row(960, 55, pointer=50)]
        self.assertEqual(sr.verdict(rows, 2.0), {"55": 1280})


class FixtureTests(unittest.TestCase):
    def test_every_case_names_a_page_and_every_question_can_be_graded(self) -> None:
        manifest = json.loads((sr.FIXTURES / "cases.json").read_text(encoding="utf-8"))
        ids, categories = set(), set()
        for case in manifest["cases"]:
            self.assertTrue((sr.FIXTURES / case["page"]).is_file(), case["page"])
            for question in case["questions"]:
                self.assertNotIn(question["id"], ids)
                ids.add(question["id"])
                self.assertIn(question["category"], sr.CATEGORIES)
                categories.add(question["category"])
                if question.get("mode") == "ref":
                    self.assertIn("ref_of", question)
                else:
                    self.assertTrue(question["answer"])
        self.assertEqual(categories, set(sr.CATEGORIES), "every category has questions")


if __name__ == "__main__":
    unittest.main()
