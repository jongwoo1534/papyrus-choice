"""Build a local inspection session from endpoints alone. Never upload the HTML."""

import argparse
from itertools import islice
from pathlib import Path

import cv2

from blocks import read_block, windows
from fetch_fibers import CASES
from papyrus_choice.review import MAX_SPANS, Pair, html, records, write_new


def prepare(key, directory, first, limit, rank="impact"):
    if first < 0 or not 1 <= limit <= MAX_SPANS:
        raise ValueError("Choose a non-negative start and 1 to 64 spans")
    vol, skel, offset = read_block(directory, key)
    source = windows(skel, offset, vol.shape, span=96, margin=6, mininterior=4)
    pairs = [
        Pair("example-" + str(i + 1), w.clicks[0, ::-1], w.clicks[-1, ::-1])
        for i, w in enumerate(islice(source, first, first + limit), start=first)
    ]
    if not pairs:
        raise ValueError("No examples at this position")
    return records(vol, pairs, offset[::-1], rank=rank)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("block", choices=sorted(CASES))
    p.add_argument("--data", default="data")
    p.add_argument("--first", default=0, type=int)
    p.add_argument("--count", default=8, type=int)
    p.add_argument(
        "--rank",
        choices=("impact", "gap"),
        default="impact",
        help="Order spans by model effect or A/B separation at the question plane",
    )
    p.add_argument("--out", type=Path, required=True)
    o = p.parse_args()
    if o.out.suffix.lower() != ".html" or o.out.exists():
        p.error("Pick a new HTML filename")
    cv2.setNumThreads(1)
    data = prepare(o.block, o.data, o.first, o.count, o.rank)
    write_new(o.out, html(data))
    print("Review contains CT samples. This is a local research file. Keep it private.")
    print("Displayed", len(data["cases"]), "pairs ranked by", o.rank)


if __name__ == "__main__":
    main()
