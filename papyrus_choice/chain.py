"""Join reviewed consecutive pairs of an original VC3D file into NEW geometry.

Every skipped, deferred or missing span breaks the chain. The source is read-only.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np

from .extract import as_vc3d, read_review
from .review import pairs_vc3d, write_new


def selected_runs(original, meta, decisions):
    cases = meta["cases"]
    if meta.get("synthetic") or not 1 <= len(cases) <= 64:
        raise ValueError("Use a review generated with --vc3d")
    if (
        decisions["format"] != "papyrus-choice-1"
        or decisions["batch"] != meta["batch"]
        or len(decisions["decisions"]) != len(cases)
    ):
        raise ValueError("Mismatched decisions")
    indices = {}
    for c, d in zip(cases, decisions["decisions"]):
        if not re.fullmatch("span-[0-9]{4,10}", c["id"]) or c["id"] != d["id"]:
            raise ValueError("Expected matching VC3D span IDs")
        i = int(c["id"][5:])
        if i in indices or c["id"] != f"span-{i:04d}":
            raise ValueError("Duplicate or malformed span")
        indices[i] = (c, d)
    first = min(indices)
    if sorted(indices) != list(range(first, first + len(cases))):
        raise ValueError("Expected the consecutive input of one VC3D review")
    pairs = pairs_vc3d(original, np.zeros(3), first, len(cases))
    if len(pairs) != len(cases):
        raise ValueError("Original controls do not match the review")
    runs = []
    active = None
    for i, pair in enumerate(pairs, first):
        c, d = indices[i]
        if c["id"] != pair.key:
            raise ValueError("Wrong control index")
        anchors = np.stack([pair.start, pair.end])
        for side in ("A", "B", "C"):
            line = np.asarray(c["points"][side]["xyz"], float)
            if (
                line.ndim != 2
                or line.shape[1] != 3
                or len(line) < 2
                or not np.all(np.isfinite(line))
                or not np.allclose(line[[0, -1]], anchors, rtol=0, atol=2.0e-6)
            ):
                raise ValueError("Original controls do not match the review")
        doc = as_vc3d(c, d, False, meta["version"])
        if doc is None:
            active = None
            continue
        if active is None:
            active = {
                "type": "vc3d_fiber",
                "version": 4,
                "generation": 1,
                "control_points": [{"position": pair.start.tolist()}],
                "line_points": [pair.start.tolist()],
                "papyrus_choice": dict(
                    role="proposal", version=meta["version"], synthetic=False, spans=[]
                ),
            }
            runs.append((i, active))
        active["control_points"].append({"position": pair.end.tolist()})
        active["line_points"].extend(doc["line_points"][1:-1])
        active["line_points"].append(pair.end.tolist())
        active["papyrus_choice"]["spans"].append(
            dict(index=i, choice=d["side"], fraction=doc["papyrus_choice"]["fraction"])
        )
    return runs


def save(original, review, choices, out):
    if Path(choices).stat().st_size > 102400:
        raise ValueError("Unexpected decision file size")
    meta = read_review(review)
    decisions = json.loads(Path(choices).read_text(encoding="utf8"))
    runs = selected_runs(original, meta, decisions)
    directory = Path(out)
    directory.mkdir(exist_ok=False)
    for start, obj in runs:
        stop = start + len(obj["control_points"]) - 1
        name = f"proposal-controls-{start:04d}-{stop:04d}.json"
        write_new(directory / name, json.dumps(obj, indent=2, allow_nan=False) + "\n")
    return len(runs)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("original", type=Path, help="Original VC3D fiber JSON used to build this review")
    p.add_argument("review", type=Path, help="Offline review generated using --vc3d")
    p.add_argument("decisions", type=Path, help="Matching saved decisions file")
    p.add_argument(
        "--out", type=Path, required=True, help="New directory for geometry-only proposals"
    )
    o = p.parse_args()
    try:
        n = save(o.original, o.review, o.decisions, o.out)
    except (ValueError, KeyError, OSError) as e:
        p.error(str(e))
    print(
        "Wrote",
        n,
        "run(s). Check geometry separately. Source metadata and original tags are omitted.",
    )


if __name__ == "__main__":
    main()
