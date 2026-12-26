"""Check ordering and explicit breaks with a small, synthetic VC3D fiber."""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from papyrus_choice.chain import save, selected_runs
from papyrus_choice.review import html, pairs_vc3d, records, write_new
from papyrus_choice.synthetic import example


class TestChains(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.tmp.name)
        image, a, b = example()
        cls.base = np.array([312.2, 500.6, 1000.1])
        controls = np.linspace(a[::-1], b[::-1], 6) + cls.base
        cls.path = cls.root / "original.json"
        cls.original = dict(
            type="vc3d_fiber",
            version=4,
            generation=7,
            line_points=controls.tolist(),
            control_points=[dict(position=p.tolist()) for p in controls],
        )
        write_new(cls.path, json.dumps(cls.original))
        pairs = pairs_vc3d(cls.path, cls.base, 1, 4)
        cls.session = records(image, pairs[::-1], cls.base, rank="gap")
        cls.review = cls.root / "test.html"
        write_new(cls.review, html(cls.session))

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def choices(self, pattern):
        return dict(
            format="papyrus-choice-1",
            batch=self.session["batch"],
            decisions=[
                dict(id=c["id"], side=pattern[int(c["id"][5:]) - 1], weight=0.5)
                for c in self.session["cases"]
            ],
        )

    def test_breaks(self):
        for skip in ["X", ""]:
            r = selected_runs(self.path, self.session, self.choices(["C", "A", skip, "B"]))
            self.assertEqual([key for key, o in r], [1, 4])
            for (i, z), n in zip(r, [3, 2]):
                self.assertEqual(z["control_points"], self.original["control_points"][i : i + n])
                points = z["line_points"]
                self.assertTrue(all(points.count(c["position"]) == 1 for c in z["control_points"]))
                self.assertEqual(len(z["papyrus_choice"]["spans"]), n - 1)
        self.assertEqual(selected_runs(self.path, self.session, self.choices("XXXX")), [])

    def test_source_unchanged(self):
        f = self.root / "picks.json"
        write_new(f, json.dumps(self.choices("ABCX")))
        out = self.root / "derived"
        self.assertEqual(save(self.path, self.review, f, out), 1)
        with self.assertRaises(FileExistsError):
            save(self.path, self.review, f, out)
        self.assertEqual(json.loads(self.path.read_text()), self.original)
        self.assertEqual([x.name for x in out.glob("*")], ["proposal-controls-0001-0004.json"])
        obj = json.loads((out / "proposal-controls-0001-0004.json").read_text())
        self.assertEqual([i["index"] for i in obj["papyrus_choice"]["spans"]], [1, 2, 3])

    def test_refuse_altered_original(self):
        d = self.choices("XABA")
        d["batch"] = "mismatch"
        with self.assertRaises(ValueError):
            selected_runs(self.path, self.session, d)
        for i, change in enumerate(
            [{"segment_to_next": {"tags": ["gap"]}}, {"position": [0, 0, 0]}]
        ):
            copy = json.loads(self.path.read_text())
            copy["control_points"][1].update(change)
            false = self.root / f"different{i}.json"
            write_new(false, json.dumps(copy))
            with self.assertRaises(ValueError):
                selected_runs(false, self.session, self.choices("XABA"))
