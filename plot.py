"""Render two accessible SVG summaries from the aggregate research release."""

import argparse
import json
from html import escape
from pathlib import Path

ink = "#18292a"
quiet = "#496263"
paper = "#f7f7f2"
dust = "#d6dfdc"
colors = ["#7a8399", "#007666", "#ba4e20", "#29476a"]


class Chart:
    def __init__(self, h, title, description):
        self.a = [
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 968 {h}" width="968" height="{h}" role="img" aria-labelledby="title desc">',
            '<title id="title">'
            + escape(title)
            + '</title><desc id="desc">'
            + escape(description)
            + "</desc>",
            f'<rect width="968" height="{h}" fill="{paper}"/>',
            '<g font-family="Inter, Arial, Helvetica, sans-serif">',
        ]

    def line(self, x1, y1, x2, y2, color=dust, width=1):
        self.a.append(
            f'<path d="M{x1:.1f} {y1:.1f} L{x2:.1f} {y2:.1f}" fill="none" stroke="{color}" stroke-width="{width}"/>'
        )

    def text(self, x, y, label, size=16, color=quiet, weight=400, anchor="start"):
        self.a.append(
            f'<text x="{x:.2f}" y="{y:.2f}" font-size="{size}" text-anchor="{anchor}" fill="{color}" font-weight="{weight}">{escape(str(label))}</text>'
        )

    def block(self, x, y, w, h, color):
        self.a.append(
            f'<rect x="{x:.2f}" y="{y:.2f}" width="{w:.2f}" height="{h:.2f}" rx="2" fill="{color}"/>'
        )

    def put(self, path):
        with path.open("x", encoding="utf-8", newline="\n") as f:
            f.write("\n".join(self.a + ["</g></svg>", ""]))


def plot_budget(d):
    c = Chart(
        566,
        "Which spans should get one question?",
        "Mean reduction in distance per simulated answer on the three Scroll 5 blocks. Random, effect and separation are compared at a fixed 20 percent budget.",
    )
    t = c.text
    t(36, 38, "PAPYRUS CHOICE   /   01     •     SCROLL 5", 14, colors[1], 700)
    t(36, 80, "Which spans should get one question?", 34, ink, 700)
    t(
        36,
        112,
        f"{d['budget']['budget']:,} simulated correct answers across {d['spans']:,} spans. Higher bars mean more error removed per answer.",
        18,
    )
    methods = [
        ("uniform", "Uniform subset"),
        ("impact", "Predicted effect"),
        ("split", "A/B separation"),
    ]
    for j, (_, label) in enumerate(methods):
        x = 232 + j * 228
        c.block(x, 138, 17, 17, colors[j])
        t(x + 25, 153, label, 16, ink, 600)

    def x(v):
        return 232 + v * 805

    for j in range(5):
        q = j * 0.2
        c.line(x(q), 173, x(q), 476)
        t(x(q), 497, f"{q:.1f}", 15, quiet, 400, "middle")
    for j, (k, r) in enumerate([*d["by_block"].items(), ("Pooled", d)]):
        y = 184 + j * 74
        t(36, y + 22, k, 19, ink, 700)
        t(36, y + 45, f"{r['budget']['budget']:,} / {r['spans']:,} reviewed", 14)
        for m, (field, label) in enumerate(methods):
            v = r["budget"][field]["gain_per_answer"]
            a = y + m * 18
            c.block(232, a, x(v) - 232, 13, colors[m])
            t(x(v) + 7, a + 12, f"{v:.3f}", 14, ink, 600)
        if j < 3:
            c.line(36, y + 61, 932, y + 61)
    t(232, 523, "Reduction in mean path error (voxels per answer)", 16, ink, 600)
    t(
        36,
        551,
        "Within each block, 20% of spans receive a full update. Uniform values are exact expectations. No human answers were measured.",
        14,
    )
    return c


def plot_errors(d):
    c = Chart(
        514,
        "When an answer is wrong",
        "Expected error in voxels with increasing independent answer flips. Half updates are preferable to full updates at 20 and 30 percent flip probability in this simulation.",
    )
    t = c.text
    t(36, 38, "PAPYRUS CHOICE   /   02     •     ERROR SENSITIVITY", 14, colors[1], 700)
    t(36, 80, "What if the reviewer picks the other side?", 33, ink, 700)
    t(
        36,
        111,
        "Every span receives a simulated answer. Each answer is independently flipped with the probability shown.",
        17,
    )
    t(36, 145, "Mean error in voxels, lower is better", 16, ink, 600)

    def X(i):
        return 124 + i * 171

    def Y(y):
        return 400 - 500 * (y - 2.4)

    for i in range(5):
        q = 2.4 + 0.1 * i
        c.line(100, Y(q), 678, Y(q))
        t(83, Y(q) + 5, f"{q:.1f}", 16, quiet, 400, "end")
    for i in range(4):
        c.line(X(i), 185, X(i), 410)
        t(X(i), 434, f"{10 * i}%", 17, ink, 600, "middle")
    base = d["errors"]["auto"]
    c.line(100, Y(base), 678, Y(base), colors[0], 3)
    t(731, 208, "Automatic", 18, colors[3], 700)
    t(731, 232, f"{base:.3f} at every rate", 15)
    for j, (key, label) in enumerate([("ask", "Full update"), ("ask_soft", "Half update")]):
        values = [d["errors"][key + suffix] for suffix in ["", "_noise10", "_noise20", "_noise30"]]
        color = colors[2 - j]
        for i, (a, b) in enumerate(zip(values, values[1:])):
            c.line(X(i), Y(a), X(i + 1), Y(b), color, 4)
        for i, v in enumerate(values):
            x, y = X(i), Y(v)
            c.block(x - 6, y - 6, 12, 12, color)
            dy = -13 if (j == 1) == (i < 2) else 27
            shift = 0
            if (i, j) in ((0, 0), (1, 0), (3, 0)):
                shift = -5
            if (i, j) == (3, 0):
                dy = -16
            if (i, j) == (0, 0):
                dy = -16
                shift = -39
            t(x + shift, y + dy, f"{v:.3f}", 15, color, 700, "middle")
        t(731, 287 + j * 67, label, 18, color, 700)
        t(731, 310 + j * 67, f"{values[2]:.3f} at 20%", 15)
    t(36, 475, "Independent flip probability", 17, ink, 600)
    t(
        36,
        499,
        f"Exact mixture of correct and opposite choices across {d['spans']:,} spans. Real mistakes may cluster in harder cases.",
        14,
    )
    return c


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results", default="results.json", type=Path)
    p.add_argument("--out", required=True, type=Path)
    opts = p.parse_args()
    d = json.loads(opts.results.read_text(encoding="utf8"))["large"]
    opts.out.mkdir(parents=True, exist_ok=True)
    plot_budget(d).put(opts.out / "budget.svg")
    plot_errors(d).put(opts.out / "noise.svg")


if __name__ == "__main__":
    main()
