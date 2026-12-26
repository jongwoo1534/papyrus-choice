"""Synthetic tests for private comparisons, rankings and score accounting."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np

from compare import (
    check_proposal,
    document,
    get_selection,
    panel,
    session_files,
    summary,
)
from papyrus_choice.review import Pair, html, records, solve, write_new
from papyrus_choice.synthetic import example


class TestComparison(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cv2.setNumThreads(1)
        cls.array, p, q = example()
        cls.pair = Pair("example-1", p[::-1], q[::-1])
        cls.model, cls.origin = solve(cls.array, cls.pair)
        cls.actual = records(cls.array, [cls.pair], rank="gap")

    def test_display(self):
        # A private comparison item needs the input crop in the model's own frame.
        from papyrus_choice import Bridge

        m = Bridge(self.array, self.pair.start[::-1], self.pair.end[::-1])
        item = panel(m, self.array, m.center)
        self.assertEqual(len(item["positions"]), len(m.center))
        self.assertEqual(set(item["lines"]), {"flow", "auto", "answer"})
        self.assertIn(item["side"], {"A", "B"})
        self.assertGreater(len(item["pixels"]), 100)

    def test_rank(self):
        a, b = self.pair.start, self.pair.end
        pair2 = Pair("example-2", a, 0.65 * b + 0.35 * a)
        batch = records(self.array, [pair2, self.pair], rank="gap")
        self.assertGreaterEqual(batch["cases"][0]["gap"], batch["cases"][1]["gap"])
        self.assertIn("sorted by candidate separation", html(batch))
        self.assertIn("sorted by predicted effect", html(records(self.array, [pair2])))
        with self.assertRaises(ValueError):
            records(self.array, [self.pair], rank="unknown")
        rows = [dict(auto=1, ask=1 - i / 100, impact=i) for i in range(100)]
        self.assertEqual(sorted(get_selection(rows)), [82, 90, 97])

    def test_review(self):
        b = self.actual
        doc = dict(
            format="papyrus-choice-1",
            batch=b["batch"],
            decisions=[dict(id="example-1", side="A", weight=0.5)],
        )
        with TemporaryDirectory() as folder:
            d = Path(folder)
            review = d / "private.html"
            write_new(review, html(b))
            picks = d / "choices.json"
            write_new(picks, json.dumps(doc))
            got = session_files(review, picks)
            self.assertEqual(list(got), [0])
            xyz = check_proposal(self.model, self.origin[::-1], got[0], "test")
            np.testing.assert_allclose(
                xyz, (self.model.center + self.model.choices().left) * 0.5, atol=2.0e-6
            )
            with self.assertRaises(ValueError):
                check_proposal(self.model, 1.0 + self.origin[::-1], got[0], "test")
            doc["batch"] = "other"
            picks.write_text(json.dumps(doc), encoding="utf-8")
            with self.assertRaises(ValueError):
                session_files(review, picks)

    def test_empty_and_mixed_votes(self):
        a = {"loss": {"flow": 5, "auto": 4, "answer": 3}, "side": "A", "review": {"side": "X"}}
        b = {"loss": dict(a["loss"], user=3.5), "side": "B", "review": {"side": "A"}}
        c = {"loss": dict(a["loss"], user=4), "side": "A", "review": {"side": "C"}}
        self.assertIsNone(summary([a])["human"]["selected_auto"])
        result = summary([a, b, c])["human"]
        self.assertEqual((result["exports"], result["votes"], result["agree"]), (2, 1, 0))
        self.assertEqual(result["selected_user"], 3.75)
        self.assertAlmostEqual(result["fallback"], 11.5 / 3)
        self.assertNotIn("@@DATA@@", document("s5-06494", [a, b, c]))
