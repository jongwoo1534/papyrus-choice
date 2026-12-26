"""Regenerate aggregate statistics and a descriptive comparison from study.py CSV files.

No local path, tree identifiers, coordinates or per-span results are written.
A budget means a specified number of hypothetical answers, not time in seconds.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

from study import HELD, PILOT

LARGE = ("s5-06494", "s5-06994", "s5-07994")
SOLVERS = ("line", "flow", "auto", "ask", "ask_soft", "middle", "middle_soft")
SCORES = (
    "auto",
    "ask",
    "middle",
    "ask_soft",
    "middle_soft",
    "ask_noise10",
    "ask_noise20",
    "ask_noise30",
    "ask_soft_noise10",
    "ask_soft_noise20",
    "ask_soft_noise30",
    "ask_flip",
    "ask_softflip",
)
SELECTORS = ("impact", "dispersal", "split", "length")


def read(directory, key):
    base = Path(directory) / key
    with open(base.with_suffix(".csv"), encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    if not rows or any(row["block"] != key for row in rows):
        raise ValueError("Missing rows or incorrect block")
    meta = json.loads(base.with_suffix(".json").read_text(encoding="utf-8"))
    if not len(meta) == 2:
        raise ValueError("Expected a hash for each input file")
    return rows, meta


def series(rows, key):
    x = np.array([float(r[key]) for r in rows])
    if not np.isfinite(x).all():
        raise ValueError("Nonfinite measurements")
    return x


def macro(rows, key):
    groups = defaultdict(list)
    for r in rows:
        groups[(r["block"], r["tree"])].append(float(r[key]))
    return float(np.mean([np.mean(v) for v in groups.values()]))


def measures(rows, key):
    values = series(rows, key)
    d = series(rows, "auto") - values
    far = [r for r in rows if int(r["far_n"]) > 0]
    result = dict(
        mean=values.mean(),
        median=np.median(values),
        p90=np.quantile(values, 0.90),
        mean_peak=series(rows, key + "_peak").mean(),
        tree_macro=macro(rows, key),
        over4=int(sum(values > 4)),
        peak_over5=int(sum(series(rows, key + "_peak") > 5)),
        better=int(sum(d > 0)),
        worse=int(sum(d < 0)),
        worse_by_over_one=int(sum(d < -1.0)),
    )
    if far and key != "line":
        result["away"] = series(far, key + "_far").mean()
    return result


def costs(table, fraction):
    ranks = defaultdict(list)
    for block, rows in table.items():
        n = len(rows)
        count = round(fraction * n)
        if not 1 <= count <= n:
            raise ValueError("Budget too small for one or more blocks")
        for field in SELECTORS:
            order = np.argsort(-series(rows, field), kind="stable")
            mask = np.zeros(n)
            mask[order[:count]] = 1.0
            ranks[field].extend(mask)
        ranks["uniform"].extend([count / n] * n)
    rows = [r for block in table.values() for r in block]
    auto = series(rows, "auto")
    reviewed = round(sum(ranks["uniform"]))
    result = {"budget": reviewed}
    for key, mask in ranks.items():
        weights = np.array(mask)
        if not math.isclose(weights.sum(), reviewed):
            raise ValueError("Different counts")

        def gain(s):
            return float(weights @ (auto - series(rows, s))) / reviewed

        def value(s):
            return float(auto.mean() - gain(s) * (reviewed / len(rows)))

        out = dict(
            gain_per_answer=gain("ask"),
            mean=value("ask"),
            mean_midpoint=value("middle"),
            soft=value("ask_soft"),
            soft_flip20=value("ask_soft_noise20"),
            gain_soft_flip20=gain("ask_soft_noise20"),
            mean_flip20=value("ask_noise20"),
            asked_over4=weights @ (auto > 4),
            mean_over4=(1.0 - weights) @ (auto > 4) + weights @ (series(rows, "ask") > 4),
            worsened=weights @ (series(rows, "ask") > auto),
        )
        result[key] = out
    return result


def summarize(table):
    rows = [r for block in table.values() for r in block]
    n = len(rows)
    if not n:
        raise ValueError("Empty result")
    groups = set((r["block"], r["tree"]) for r in rows)
    away = sum(int(r["far_n"]) > 0 for r in rows)

    def avg(k):
        return series(rows, k).mean()

    fixed = costs(table, 0.20)
    return dict(
        spans=n,
        trees=len(groups),
        interior=sum(int(r["interior"]) for r in rows),
        away_spans=away,
        away_vertices=sum(int(r["far_n"]) for r in rows),
        mean_length=avg("length"),
        median_separation=float(np.median(series(rows, "split"))),
        median_margin=float(np.median(series(rows, "ask_distance"))),
        near_cut=int(sum(series(rows, "ask_distance") < 0.5)),
        methods={s: measures(rows, s) for s in SOLVERS},
        errors={s: avg(s) for s in SCORES},
        budget=fixed,
        contrast=fixed["impact"]["gain_per_answer"] - fixed["uniform"]["gain_per_answer"],
    )


def group(directory, keys):
    source = {}
    table = {}
    for key in keys:
        rows, meta = read(directory, key)
        source.update(meta)
        table[key] = rows
    out = summarize(table)
    out["by_block"] = {k: summarize({k: table[k]}) for k in keys}
    out["sensitivity"] = {
        str(percent): costs(table, percent / 100) for percent in [5, 10, 20, 50, 100]
    }
    if len(keys) > 1:
        out["omit"] = {}
        for key in keys:
            scores = costs({k: v for k, v in table.items() if k != key}, 0.20)
            out["omit"][key] = (
                scores["impact"]["gain_per_answer"] - scores["uniform"]["gain_per_answer"]
            )
    return out, source


def round_all(z):
    if isinstance(z, dict):
        return {k: round_all(x) for k, x in z.items()}
    if isinstance(z, (float, np.floating)):
        return round(float(z), 6)
    if isinstance(z, np.integer):
        return int(z)
    if isinstance(z, (list, tuple)):
        return [round_all(q) for q in z]
    return z


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot")
    parser.add_argument("--small")
    parser.add_argument("--large")
    parser.add_argument("--out", required=True)
    opt = parser.parse_args()
    result = {}
    hashes = {}
    for stage, path, keys in [
        ("pilot", opt.pilot, PILOT),
        ("small", opt.small, HELD),
        ("large", opt.large, LARGE),
    ]:
        if not path:
            continue
        data, meta = group(path, keys)
        hashes.update(meta)
        result[stage] = data
        print(
            stage,
            data["spans"],
            "spans. Difference in gain per answer at 20% vs uniform:",
            round(data["contrast"], 5),
        )
    if not result:
        parser.error("Supply one or more input folders")
    result["inputs"] = hashes
    with open(opt.out, "x", encoding="utf-8", newline="\n") as f:
        json.dump(round_all(result), f, indent=2, sort_keys=True, allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    main()
