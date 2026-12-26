"""Make a private visual comparison or score a review against the withheld NML.

Uses the same frozen windows as study.py. No network calls and no changes to labels.
"""

from __future__ import annotations

import argparse
import base64
import csv
import json
import re
from itertools import islice
from pathlib import Path

import cv2
import numpy as np

from blocks import read_block, windows
from fetch_fibers import CASES, digest, paths
from papyrus_choice import Bridge
from papyrus_choice.extract import as_vc3d, read_review
from papyrus_choice.review import display_pixels, write_new
from study import at_crossing, gaps, standard_flow


def get_selection(rows):
    """Three fixed ranks (0.1, 0.5, 0.9) by observed benefit within the first 20%."""
    top = round(0.20 * len(rows))
    if top < 5:
        raise ValueError("Supply a complete study block")
    ranked = sorted(range(len(rows)), key=lambda i: -float(rows[i]["impact"]))[:top]
    gained = sorted(ranked, key=lambda i: float(rows[i]["auto"]) - float(rows[i]["ask"]))
    return {gained[round(q * (top - 1))]: f"{q:.0%} gain rank" for q in [0.1, 0.5, 0.9]}


def signed_distances(model, curve):
    return (curve - model.a) @ model.frame.T


def panel(model, volume, clicks):
    q = model.choices()
    k = q.cut.station
    a, _, margin = at_crossing(model, clicks, q.cut)
    oracle = q.left if a else q.right
    sample = display_pixels(volume, model)
    return dict(
        n=model.n,
        positions=model.d.round(5).tolist(),
        pixels=base64.b64encode(sample.tobytes()).decode("ascii"),
        mask=base64.b64encode(
            np.packbits(model.outside.ravel(), bitorder="little").tobytes()
        ).decode("ascii"),
        station=int(k),
        side="A" if a else "B",
        axis=q.cut.direction.tolist(),
        threshold=float(q.cut.threshold),
        margin=round(margin, 3),
        reference=signed_distances(model, clicks).round(5).tolist(),
        lines=dict(flow=standard_flow(model), auto=model.center, answer=oracle),
    )


def session_files(review, decisions):
    root = read_review(review)
    if root.get("synthetic") or Path(decisions).stat().st_size > 102400:
        raise ValueError("Use an inspect_block.py session and the corresponding decision file")
    picks = json.loads(Path(decisions).read_text(encoding="utf-8"))
    cases = root["cases"]
    if (
        picks.get("format") != "papyrus-choice-1"
        or picks["batch"] != root["batch"]
        or len(picks["decisions"]) != len(cases)
        or not 1 <= len(cases) <= 64
    ):
        raise ValueError("Mismatched decision file")
    sessions = {}
    for case, pick in zip(cases, picks["decisions"]):
        key = case["id"]
        if pick["id"] != key or re.fullmatch("example-[1-9][0-9]{0,5}", key) is None:
            raise ValueError("Expected matching inspect_block.py IDs")
        i = int(key[8:]) - 1
        if i in sessions:
            raise ValueError("Repeated example")
        proposal = as_vc3d(case, pick, False, root["version"])
        sessions[i] = (case, pick, proposal)
    return sessions


def check_proposal(model, offset, session, block):
    case, pick, doc = session
    paths = model.choices()
    if (
        case["cut"] != paths.cut.station
        or abs(case["threshold"] - paths.cut.threshold) > 1.0e-6
        or not np.allclose(case["axis"], paths.cut.direction, atol=1.0e-6, rtol=0)
    ):
        raise ValueError(
            f"Question mismatch for {block}. Use the same input files and numerical libraries."
        )
    for key, curve in [("C", model.center), ("A", paths.left), ("B", paths.right)]:
        g = np.asarray(case["points"][key]["xyz"])[:, ::-1]
        if curve.shape != g.shape or not np.allclose(g, curve + offset, atol=5e-4, rtol=0):
            raise ValueError(f"Geometry mismatch for {block}. Check inputs and library versions.")
    if doc is None:
        return None
    return np.array(doc["line_points"])[:, ::-1] - offset


def prepare(block, folder, limit=3, study=None, sessions=None):
    volume, labels, offset = read_block(folder, block)
    master = windows(labels, offset, volume.shape, span=96, margin=6, mininterior=4)
    rows = None
    if study:
        prefix = Path(study) / block
        md = json.loads(prefix.with_suffix(".json").read_text(encoding="utf-8"))
        if md != {p.name: digest(p) for p in paths(folder, block)}:
            raise ValueError("Study and inputs differ")
        with prefix.with_suffix(".csv").open(encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        selected = get_selection(rows)
        source = master
    elif sessions:
        selected = {i: "Reviewed session" for i in sessions}
        source = islice(master, max(sessions) + 1)
    else:
        selected = {i: "First eligible" for i in range(limit)}
        source = islice(master, limit)
    cases = []
    found = 0
    for i, ex in enumerate(source):
        found += 1
        if i not in selected:
            continue
        p = ex.clicks
        model = Bridge(volume, p[0], p[-1])
        obj = panel(model, volume, p)
        obj["label"] = selected[i]
        obj["index"] = i + 1
        curves = obj.pop("lines")
        if sessions:
            choice = check_proposal(model, offset, sessions[i], block)
            pick = sessions[i][1]
            obj["review"] = dict(side=pick["side"], weight=pick["weight"])
            if choice is not None:
                curves["user"] = choice
        obj["loss"] = {k: float(gaps(p[1:-1], path).mean()) for k, path in curves.items()}
        if rows:
            row = rows[i]
            if (
                row["block"] != block
                or [int(row[k]) for k in ("tree", "start", "end")] != [ex.tree, ex.i, ex.j]
                or any(
                    abs(float(row["ask" if k == "answer" else k]) - val) > 1.0e-3
                    for k, val in obj["loss"].items()
                )
            ):
                raise ValueError("Study run differs. Check inputs and versions.")
        obj["paths"] = {
            k: signed_distances(model, path).round(5).tolist() for k, path in curves.items()
        }
        cases.append(obj)
    if rows:
        if found != len(rows):
            raise ValueError("Use the complete study output")
        cases.sort(key=lambda c: c["loss"]["auto"] - c["loss"]["answer"])
    if len(cases) != len(selected):
        raise ValueError("Requested spans missing")
    return cases


def summary(cases):
    """Pair selected decisions with their own baselines. Also show the all-span effect."""

    def avg(seq, key):
        return float(np.mean([c["loss"][key] for c in seq])) if seq else None

    out = dict(n=len(cases), means={k: avg(cases, k) for k in ("flow", "auto", "answer")})
    if "review" in cases[0]:
        chosen = [c for c in cases if "user" in c["loss"]]
        binary = [c for c in chosen if c["review"]["side"] in ("A", "B")]
        out["human"] = dict(
            exports=len(chosen),
            votes=len(binary),
            agree=sum(c["side"] == c["review"]["side"] for c in binary),
            selected_auto=avg(chosen, "auto"),
            selected_user=avg(chosen, "user"),
            fallback=float(np.mean([c["loss"].get("user", c["loss"]["auto"]) for c in cases])),
        )
    return out


def document(block, cases):
    data = dict(block=block, summary=summary(cases), cases=cases)
    s = json.dumps(data, allow_nan=False, separators=(",", ":")).replace("<", r"\u003c")
    template = Path(__file__).with_name("comparison.html").read_text(encoding="utf-8")
    if template.count("@@DATA@@") != 1:
        raise ValueError("Invalid template")
    return template.replace("@@DATA@@", s)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("block", choices=sorted(CASES))
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--data", default="data")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--first", type=int, help="First N eligible spans (1 to 64, default 3)")
    mode.add_argument(
        "--study", help="Full study output folder for this block, for fixed gain ranks"
    )
    mode.add_argument(
        "--score",
        nargs=2,
        metavar=("REVIEW_HTML", "DECISIONS_JSON"),
        help="Check a blind inspect_block.py session locally",
    )
    o = p.parse_args()
    if o.out.suffix.lower() != ".html" or o.out.exists():
        p.error("Choose a new HTML file")
    if o.first is not None and not 1 <= o.first <= 64:
        p.error("Choose 1 to 64 spans")
    cv2.setNumThreads(1)
    sessions = session_files(*o.score) if o.score else None
    cases = prepare(o.block, o.data, o.first or 3, o.study, sessions)
    write_new(o.out, document(o.block, cases))
    print(json.dumps(summary(cases), indent=2, allow_nan=False))
    print("This file reveals private reference labels and CT samples. Keep it local.")


if __name__ == "__main__":
    main()
