"""Open a local TIFF, Zarr v2 base array or procedural example. Write a new HTML review."""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np

from .review import Pair, html, pairs_csv, pairs_vc3d, records, volume, write_new
from .synthetic import example


def parser():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "volume", type=Path, nargs="?", help="Local ZYX TIFF or Zarr v2 array directory"
    )
    group = ap.add_mutually_exclusive_group(required=True)
    group.add_argument(
        "--example", action="store_true", help="Generate a synthetic two-branch volume"
    )
    group.add_argument(
        "--from-xyz", nargs=3, type=float, metavar=("X", "Y", "Z"), help="Start in the local array"
    )
    group.add_argument(
        "--pairs", type=Path, help="CSV with local coordinates. Header id,x1,y1,z1,x2,y2,z2"
    )
    group.add_argument("--vc3d", type=Path, help="VC3D fiber JSON with global XYZ control points")
    ap.add_argument(
        "--to-xyz", nargs=3, type=float, metavar=("X", "Y", "Z"), help="End in the local array"
    )
    ap.add_argument(
        "--origin",
        nargs=3,
        metavar=("X", "Y", "Z"),
        type=float,
        default=(0.0, 0.0, 0.0),
        help="Global XYZ of local voxel (0,0,0). No scaling is applied.",
    )
    ap.add_argument(
        "--first", type=int, default=0, help="First control index, zero-based, for --vc3d"
    )
    ap.add_argument("--count", type=int, default=8, help="Max consecutive control pairs for --vc3d")
    ap.add_argument(
        "--rank",
        choices=("impact", "gap"),
        default="impact",
        help="Order spans by model effect or A/B separation at the question plane",
    )
    ap.add_argument("--out", type=Path, required=True, help="Path to a new .html file")
    return ap


def run(args):
    ap = parser()
    opts = ap.parse_args(args)
    if opts.out.suffix.lower() != ".html":
        ap.error("Choose a new .html file")
    if opts.out.exists():
        ap.error("Output exists. Choose a new file.")
    if bool(opts.from_xyz) != bool(opts.to_xyz):
        ap.error("Use --from-xyz and --to-xyz together")
    if not opts.vc3d and (opts.first != 0 or opts.count != 8):
        ap.error("Use --first or --count only with --vc3d")
    origin = np.asarray(opts.origin)
    cv2.setNumThreads(1)
    if opts.example:
        if opts.volume or np.any(origin):
            ap.error("Use --example alone, without input or origin")
        a, p, q = example()
        pairs = [Pair("fork", p[::-1], q[::-1])]
    else:
        if not opts.volume:
            ap.error("A volume is required with these inputs")
        a = volume(opts.volume)
        if opts.pairs:
            pairs = pairs_csv(opts.pairs)
        elif opts.vc3d:
            pairs = pairs_vc3d(opts.vc3d, origin, opts.first, opts.count)
        else:
            pairs = [Pair("pair", opts.from_xyz, opts.to_xyz)]
    info = records(a, pairs, origin, opts.example, opts.rank)
    write_new(opts.out, html(info))
    print(f"Wrote {opts.out.name} with {len(pairs)} span(s). Open it locally in a browser.")
    if not opts.example:
        print(
            "Contains local volume samples and global coordinates. Keep data permissions in mind."
        )
    return info


if __name__ == "__main__":
    try:
        run(None)
    except (ValueError, ArithmeticError, FileNotFoundError, ImportError, KeyError) as error:
        raise SystemExit(str(error)) from None
