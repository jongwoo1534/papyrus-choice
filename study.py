"""Frozen, no-training study of one binary answer on held-out clicks."""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import cv2
import numpy as np

from blocks import read_block, windows
from fetch_fibers import CASES, digest, paths
from papyrus_choice.model import Bridge, Settings

PILOT = ("s5-03997", "s5-07997")
HELD = ("s5-14997", "s1-00497a", "s1-00497b", "s1-00997", "s1-08997", "s1-10997")


def gaps(points, curve):
    """Exact distances to a continuous piecewise linear curve, in voxels."""
    edge = np.diff(curve, axis=0)
    delta = points[:, None, :] - curve[None, :-1, :]
    denom = np.maximum(np.sum(edge**2, axis=1), 1.0e-18)
    u = (np.sum(delta * edge, axis=-1) / denom[None, :]).clip(0.0, 1.0)
    return np.sqrt(np.min(np.sum((delta - u[:, :, None] * edge[None, :, :]) ** 2, axis=-1), axis=1))


def shoot(field):
    """Follow dense flow from the fixed starting pixel, with bilinear interpolation."""
    c = (field.shape[1] - 1) // 2
    track = [np.full(2, float(c))]
    for f in field:
        row, col = track[-1].clip(0.0, 2 * c - 1.0e-6)
        i, j = int(row), int(col)
        step = np.array([i + 1 - row, row - i]) @ f[i : i + 2, j : j + 2].reshape(2, 4)
        delta = np.array([j + 1 - col, col - j]) @ step.reshape(2, 2)
        track.append(np.clip(track[-1] + delta, 0.0, 2 * c))
    return np.array(track) - c


def standard_flow(m):
    f, b = shoot(m.fwd), shoot(m.rev[::-1])[::-1]
    u = (m.d / m.d[-1])[:, None]
    return m.to_world(f * (1 - u) + b * u)


def at_crossing(m, annotated, question):
    """One simulated answer, without exposing the interpolated XY coordinate to the method."""
    x = (annotated - annotated[0]) @ m.frame.T
    d = m.d[question.station]
    i = int(np.flatnonzero(x[:, 0] >= d)[0])
    f = (d - x[i - 1, 0]) / (x[i, 0] - x[i - 1, 0])
    trans = x[i - 1, 1:] + f * (x[i, 1:] - x[i - 1, 1:])
    distance = float(trans @ question.direction - question.threshold)
    return distance < 0.0, (i - 1, i), abs(distance)


def analyze(m, p):
    raw = m.center
    held = p[1:-1]
    row = dict()

    def record(name, curve):
        d = gaps(held, curve)
        row[name] = float(np.mean(d))
        row[name + "_peak"] = float(np.max(d))
        row[name + "_over5"] = float(np.max(d) > 5.0)
        row[name + "_p90"] = float(np.quantile(d, 0.9))

    record("line", p[[0, -1]])
    record("flow", standard_flow(m))
    record("auto", raw)
    row["impact"] = float(m.scores[m.at])
    row["location"] = float(m.d[m.at] / m.d[-1])
    row["dispersal"] = float(m.variance.mean())
    selected = m.choices()
    fixed = m.choices(m.mid)
    row["split"] = selected.gap
    row["mass"] = selected.probability_a
    row["cov_ratio"] = float(
        np.mean(np.sum((selected.left - selected.right) ** 2, axis=1))
        * row["mass"]
        * (1 - row["mass"])
        / (m.scores[m.at] + 1.0e-8)
    )
    variants = {}
    support = np.ones(len(p), dtype=bool)
    support[[0, -1]] = False
    for prefix, paths0 in [("ask", selected), ("middle", fixed)]:
        ans, idx, margin = at_crossing(m, p, paths0.cut)
        support[list(idx)] = False
        correct, wrong = (paths0.left, paths0.right) if ans else (paths0.right, paths0.left)
        row[prefix + "_distance"] = margin
        record(prefix, correct)
        record(prefix + "_flip", wrong)
        record(prefix + "_soft", (correct + raw) * 0.5)
        record(prefix + "_softflip", (wrong + raw) * 0.5)
        for mode in ["", "_soft"]:
            for pct in [10, 20, 30]:
                row[prefix + mode + "_noise" + str(pct)] = (
                    (100 - pct) * row[prefix + mode]
                    + pct * row[prefix + mode + ("flip" if mode else "_flip")]
                ) / 100.0
        variants[prefix] = correct
        variants[prefix + "_soft"] = (correct + raw) * 0.5
    row["far_n"] = int(support.sum())
    for k, line in dict(auto=raw, flow=standard_flow(m), **variants).items():
        row[k + "_far"] = float(gaps(p[support], line).mean()) if support.any() else None
    return row


def evaluate(key, directory, limit=None):
    volume, labels, offset = read_block(directory, key)
    out = []
    ts = time.monotonic()
    cfg = Settings()
    for ex in windows(labels, offset, volume.shape, span=96, margin=6, mininterior=4):
        pts = ex.clicks
        m = Bridge(volume, pts[0], pts[-1], cfg)
        row = analyze(m, pts)
        row.update(
            block=key,
            tree=int(ex.tree),
            start=int(ex.i),
            end=int(ex.j),
            interior=len(pts) - 2,
            length=ex.length,
        )
        out.append(row)
        if limit and len(out) >= limit:
            break
    print(key, len(out), "spans in", round(time.monotonic() - ts, 1), "seconds", flush=True)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="data")
    parser.add_argument("--out", required=True)
    parser.add_argument("--blocks", choices=list(CASES), nargs="+", default=list(HELD))
    parser.add_argument("--limit", type=int)
    opts = parser.parse_args()
    directory = Path(opts.out)
    directory.mkdir(parents=True, exist_ok=True)
    cv2.setNumThreads(1)
    for key in opts.blocks:
        target = directory / (key + ".csv")
        if target.exists():
            raise FileExistsError("Choose a fresh output directory, preserving earlier runs.")
        rows = evaluate(key, opts.data, opts.limit)
        if not rows:
            raise ValueError("No eligible spans")
        with open(target, "w", newline="", encoding="utf8") as stream:
            writer = csv.DictWriter(stream, list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        meta = {p.name: digest(p) for p in paths(opts.data, key)}
        (directory / (key + ".json")).write_text(
            json.dumps(meta, sort_keys=True, indent=2) + "\n", encoding="utf-8"
        )


if __name__ == "__main__":
    main()
