"""Offline file operations, tiny array reads and explicit geometry checks."""

import json
import unittest
from contextlib import redirect_stdout
from importlib.util import find_spec
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import tifffile

from papyrus_choice import Bridge
from papyrus_choice.__main__ import run
from papyrus_choice.extract import extract, read_review
from papyrus_choice.review import (
    Pair,
    html,
    pairs_csv,
    pairs_vc3d,
    records,
    solve,
    volume,
    write_new,
)
from papyrus_choice.synthetic import example


class TestReview(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.image, p, q = example()
        cls.pair = Pair("id01", p[::-1], q[::-1])
        cls.origin = np.array([4000, 2000, 1000])
        cls.data = records(cls.image, [cls.pair], cls.origin, True)
        cls.record = cls.data["cases"][0]
        cls.page = html(cls.data)

    def setUp(self):
        self.directory = TemporaryDirectory()
        self.folder = Path(self.directory.name)

    def tearDown(self):
        self.directory.cleanup()

    def test_display_and_privacy(self):
        import base64

        self.assertNotIn("@@PAYLOAD@@", self.page)
        self.assertNotIn("fetch(", self.page)
        self.assertIn("connect-src 'none'", self.page)
        self.assertNotIn("<script src", self.page)
        v = self.record
        n = v["n"] ** 2 * len(v["lengths"])
        self.assertEqual(len(base64.b64decode(v["pixels"])), n)
        self.assertEqual(len(base64.b64decode(v["mask"])), (n + 7) // 8)
        with self.assertRaises(ValueError):
            Pair("</script>", [1, 2, 3], [2, 3, 4])
        with self.assertRaises(ValueError):
            Pair("folder/name", [1, 2, 3], [2, 3, 4])
        with self.assertRaises(ValueError):
            Pair("id", [1, 2, 3], [2, 3, np.nan])
        with self.assertRaises(ValueError):
            records(self.image, [self.pair, self.pair])

    def test_tiff_and_csv(self):
        f = self.folder / "in.tif"
        tifffile.imwrite(f, self.image, photometric="minisblack")
        p = self.folder / "pairs.csv"
        p.write_text("id,x1,y1,z1,x2,y2,z2\nid01,20,36,34,122,36,34\n", encoding="utf8")
        self.assertEqual(pairs_csv(p)[0].key, "id01")
        np.testing.assert_array_equal(volume(f), self.image)
        page = self.folder / "result.html"
        with redirect_stdout(StringIO()):
            run([str(f), "--pairs", str(p), "--out", str(page), "--origin", "4000", "2000", "1000"])
        data = read_review(page)
        self.assertFalse(data["synthetic"])
        self.assertEqual(data["cases"][0]["points"], self.record["points"])
        self.assertNotIn(str(self.folder), page.read_text(encoding="utf8"))
        p.write_text("x,y,z\n", encoding="utf8")
        with self.assertRaises(ValueError):
            pairs_csv(p)

    @unittest.skipUnless(find_spec("zarr"), "optional Zarr package unavailable")
    def test_zarr_matches_in_memory(self):
        import zarr

        folder = self.folder / "base.zarr"
        zarr.save_array(str(folder), self.image, chunks=(24, 32, 32))
        a = volume(folder)
        data = records(a, [self.pair], origin=self.origin, synthetic=True)
        self.assertEqual(data["batch"], self.data["batch"])

    def test_crop_without_casting_whole_array(self):
        class Sparse:
            shape = (48000, 48000, 48000)

            def __getitem__(inner, box):
                self.assertEqual(len(box), 3)
                self.assertTrue(all(t.stop - t.start <= 168 for t in box))
                inner.lo = np.array([t.start for t in box])
                size = tuple(t.stop - t.start for t in box)
                return np.ones(size, dtype=np.uint8)

        reader = Sparse()
        p = Pair("oblique", [1234.5, 2000, 3210], [1300.5, 2001, 3220])
        m, o = solve(reader, p)
        np.testing.assert_allclose(o, reader.lo[::-1])
        np.testing.assert_allclose(m.center[[0, -1], ::-1] + o, [p.start, p.end], atol=1.0e-6)
        with self.assertRaises(ValueError):
            solve(reader, Pair("too-far", p.start, p.end + 500))

    def test_crop_with_lossless_offset(self):
        padded = np.pad(self.image, [(20, 30), (50, 62), (45, 40)], mode="edge")
        offset = np.array([45.0, 50.0, 20.0])
        p = Pair("p", self.pair.start + offset, self.pair.end + offset)
        m, o = solve(padded, p)
        full = Bridge(padded, p.start[::-1], p.end[::-1])
        self.assertTrue((o > 0).all())
        np.testing.assert_allclose(full.center, m.center + o[::-1], atol=2e-4)
        np.testing.assert_array_equal(full.tiles, m.tiles)

    def test_vc3d_controls(self):
        file = self.folder / "f.json"
        pts = [(p + self.origin).tolist() for p in (self.pair.start, self.pair.end)]
        for version in (1, 3, 4):
            doc = {
                "type": "vc3d_fiber",
                "version": version,
                "line_points": [[999.0, 999.0, 999.0]],
                "control_points": pts if version == 1 else [{"position": p} for p in pts],
            }
            file.write_text(json.dumps(doc), encoding="utf8")
            (p,) = pairs_vc3d(file, self.origin)
            np.testing.assert_allclose(p.start, self.pair.start)
            np.testing.assert_allclose(p.end, self.pair.end)
        doc["control_points"][0]["segment_to_next"] = {"tags": ["gap"]}
        file.write_text(json.dumps(doc), encoding="utf8")
        with self.assertRaises(ValueError):
            pairs_vc3d(file, self.origin)

    def test_review_batch_round_trip(self):
        doc = self.folder / "review.html"
        write_new(doc, self.page)
        with self.assertRaises(FileExistsError):
            write_new(doc, "bad")
        self.assertEqual(read_review(doc)["batch"], self.data["batch"])
        for n, (side, w) in enumerate([("A", 0.5), ("B", 1.0), ("C", 1.0), ("X", 0.5), ("", 0.5)]):
            dec = {
                "format": "papyrus-choice-1",
                "batch": self.data["batch"],
                "decisions": [{"id": "id01", "side": side, "weight": w}],
            }
            f = self.folder / "d.json"
            f.write_text(json.dumps(dec), encoding="utf-8")
            out = self.folder / f"output{n}"
            count = extract(doc, f, out)
            with self.assertRaises(FileExistsError):
                extract(doc, f, out)
            if side in ("", "X"):
                self.assertEqual(count, 0)
                self.assertFalse(list(out.iterdir()))
                continue
            self.assertEqual(count, 1)
            exported = out / "proposal-id01.json"
            payload = json.loads(exported.read_text(encoding="utf-8"))
            self.assertEqual(payload["type"], "vc3d_fiber")
            self.assertEqual(payload["version"], 4)
            self.assertNotIn("segment_to_next", payload["control_points"][0])
            self.assertEqual(len(payload["control_points"]), 2)
            line = np.asarray(payload["line_points"])
            center = np.asarray(self.record["points"]["C"]["xyz"])
            expected = np.asarray(self.record["points"][side]["xyz"])
            np.testing.assert_allclose(line, (1.0 - w) * center + w * expected, atol=1e-6, rtol=0.0)
            (p,) = pairs_vc3d(exported, self.origin)
            np.testing.assert_allclose([p.start, p.end], [self.pair.start, self.pair.end])
        dec["batch"] = "wrong"
        f.write_text(json.dumps(dec), encoding="utf-8")
        with self.assertRaises(ValueError):
            extract(doc, f, self.folder / "never")
        self.assertFalse((self.folder / "never").exists())
        doc.write_text(self.page.replace('"id":"id01"', '"id":"id02"'), encoding="utf-8")
        with self.assertRaises(ValueError):
            read_review(doc)


if __name__ == "__main__":
    unittest.main()
