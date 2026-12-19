from __future__ import annotations

import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path

_SCRIPT = Path(__file__).resolve().parent.parent / "benchmarks" / "simpleqa.py"


def _load_script():
    spec = importlib.util.spec_from_file_location("benchmark_simpleqa", _SCRIPT)
    module = importlib.util.module_from_spec(spec)
    sys.modules["benchmark_simpleqa"] = module
    spec.loader.exec_module(module)
    return module


simpleqa = _load_script()


def _found(answer: str, text: str) -> bool:
    return simpleqa.contains_any(simpleqa.normalize(text), simpleqa.answer_variants(answer))


class AnswerMatchingTests(unittest.TestCase):
    def test_normalize_strips_case_accents_and_punctuation(self) -> None:
        self.assertEqual(
            simpleqa.normalize("  Barsebäck Golf & Country-Club!  "),
            "barseback golf country club",
        )

    def test_match_requires_whole_words(self) -> None:
        self.assertTrue(_found("Peters", "The award went to Peters in 1990."))
        self.assertFalse(_found("Peters", "The award went to Petersen in 1990."))
        self.assertFalse(_found("1907", "Item 19071 in the catalogue."))

    def test_trailing_period_quotes_and_article(self) -> None:
        self.assertTrue(_found("Edgar.", "His name was Edgar and he lived there."))
        self.assertTrue(_found('"Theme of Metal City"', "The track Theme of Metal City plays."))
        self.assertTrue(_found("A vineyard.", "The land became vineyard terraces."))

    def test_numbers_with_and_without_thousands_separators(self) -> None:
        self.assertTrue(_found("7,804", "a population of 7804 people"))
        self.assertTrue(_found("102510", "reported 102,510 visitors"))
        self.assertTrue(_found("29,137.40", "costs 29,137.40 euros"))

    def test_date_spellings(self) -> None:
        self.assertTrue(_found("July 21, 2022", "released on 21 July 2022 worldwide"))
        self.assertTrue(_found("1 January 2016", "effective January 1, 2016."))
        self.assertTrue(_found("May 14, 2007 ", "dated 2007-05-14 in the record"))
        self.assertFalse(_found("July 21, 2022", "released on 22 July 2022"))


class DatasetTests(unittest.TestCase):
    def test_select_questions_is_seeded_and_honours_ids(self) -> None:
        questions = [
            simpleqa.Question(id=i, question=f"q{i}", answer="a", topic="t", answer_type="Other")
            for i in range(100)
        ]
        first = simpleqa.select_questions(questions, sample=10, seed=3, ids=None)
        again = simpleqa.select_questions(questions, sample=10, seed=3, ids=None)
        self.assertEqual([q.id for q in first], [q.id for q in again])
        self.assertEqual(len(first), 10)
        picked = simpleqa.select_questions(questions, sample=10, seed=3, ids=[5, 2])
        self.assertEqual([q.id for q in picked], [5, 2])

    def test_load_questions_reads_metadata(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            csv_path = Path(tmp) / "simple_qa_test_set.csv"
            csv_path.write_text(
                "metadata,problem,answer\n"
                "\"{'topic': 'Art', 'answer_type': 'Person', 'urls': []}\",Who painted it?,Someone\n",
                encoding="utf-8",
            )
            [question] = simpleqa.load_questions(csv_path)
        self.assertEqual(question.id, 0)
        self.assertEqual(question.topic, "Art")
        self.assertEqual(question.answer_type, "Person")
        self.assertEqual(question.answer, "Someone")


class SummaryTests(unittest.TestCase):
    def test_retention_counts_only_answers_found_in_pages(self) -> None:
        def result(in_pages: bool, in_output: bool, status: str = "ok"):
            return simpleqa.QuestionResult(
                id=0, question="q", answer="a", topic="t", answer_type="Date",
                status=status, answer_in_pages=in_pages, answer_in_output=in_output,
            )

        summary = simpleqa.summarize(
            [
                result(True, True),
                result(True, False),
                result(False, False),
                result(False, False, "search_failed"),
            ]
        )
        self.assertEqual(summary["scored"], 3)
        self.assertEqual(summary["search_failed"], 1)
        self.assertAlmostEqual(summary["pct_retention"], 50.0)
        self.assertAlmostEqual(summary["pct_answer_in_output"], 100 / 3)


if __name__ == "__main__":
    unittest.main()
