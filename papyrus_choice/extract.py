"""Export reviewed proposals from an offline decisions file into a new folder."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

import numpy as np

from .review import write_new


def read_review(path):
    """Read inert JSON only. No evaluation of HTML or scripts."""
    f = Path(path)
    if f.stat().st_size > 64 * 2**20:
        raise ValueError("Unexpected review size")
    src = f.read_text(encoding="utf-8")
    prefix = '<script type="application/json" id="payload">'
    if src.count(prefix) != 1:
        raise ValueError("Expected one review payload")
    raw = src.split(prefix, 1)[1].split("</script>", 1)[0]
    meta = json.loads(raw)
    expected = meta.pop("batch")
    body = json.dumps(meta, separators=(",", ":"), allow_nan=False).encode()
    actual = hashlib.sha256(body).hexdigest()[:24]
    if actual != expected:
        raise ValueError("Review payload changed. Regenerate from trusted inputs.")
    return dict(meta, batch=expected)


def as_vc3d(case, decision, synthetic, version):
    side = decision["side"]
    weight = decision["weight"]
    if side not in ("A", "B", "C", "X", "") or isinstance(weight, bool) or weight not in (0.5, 1.0):
        raise ValueError("Unknown answer or strength")
    if side in ("", "X"):
        return None
    if side == "C":
        weight = 0.0
    base, answer = [np.asarray(case["points"][k]["xyz"], dtype=float) for k in ["C", side]]
    if base.shape != answer.shape or base.ndim != 2 or base.shape[1] != 3 or len(base) < 2:
        raise ValueError("Corrupt proposal geometry")
    path = base * (1.0 - weight) + answer * weight
    if not np.isfinite(path).all() or np.max(np.abs(path[[0, -1]] - base[[0, -1]])) > 1.0e-4:
        raise ValueError("Inconsistent proposal coordinates")
    line_points = path.round(6).tolist()
    return {
        "type": "vc3d_fiber",
        "version": 4,
        "generation": 1,
        "line_points": line_points,
        "control_points": [{"position": line_points[0]}, {"position": line_points[-1]}],
        "papyrus_choice": {
            "role": "proposal",
            "version": version,
            "choice": side,
            "fraction": weight,
            "synthetic": synthetic,
        },
    }


def extract(document, decisions, folder):
    meta = read_review(document)
    path = Path(decisions)
    if path.stat().st_size > 102400:
        raise ValueError("Unexpected decision file size")
    out = json.loads(path.read_text(encoding="utf-8"))
    if (
        out.get("format") != "papyrus-choice-1"
        or out.get("batch") != meta["batch"]
        or len(out["decisions"]) != len(meta["cases"])
    ):
        raise ValueError("Mismatched decisions")
    files = {}
    for case, pick in zip(meta["cases"], out["decisions"]):
        key = case["id"]
        if pick["id"] != key or re.fullmatch("[a-zA-Z0-9_-]{1,40}", key) is None:
            raise ValueError("Mismatched span ID")
        doc = as_vc3d(case, pick, meta["synthetic"], meta["version"])
        if doc is None:
            continue
        if key.lower() in files:
            raise ValueError("Duplicate output name")
        files[key.lower()] = (
            "proposal-" + key + ".json",
            json.dumps(doc, indent=2, allow_nan=False) + "\n",
        )
    target = Path(folder)
    target.mkdir(exist_ok=False)
    for name, body in files.values():
        write_new(target / name, body)
    return len(files)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("review", type=Path, help="Original offline review HTML")
    p.add_argument("decisions", type=Path, help="Save decisions JSON from that review")
    p.add_argument(
        "--out", type=Path, required=True, help="New folder for separate reviewed VC3D proposals"
    )
    o = p.parse_args()
    try:
        n = extract(o.review, o.decisions, o.out)
    except (ValueError, KeyError, OSError) as err:
        p.error(str(err))
    print("Wrote", n, "VC3D proposal(s). Omitted deferred and unanswered spans.")


if __name__ == "__main__":
    main()
