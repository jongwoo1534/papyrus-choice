"""Iterate the unbranched runs of WEBKNOSSOS NML in a finite ZYX crop.
Written for Vesuvius fiber-skeletons 2025-07 Dataset001.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from xml.etree import ElementTree as ET

import numpy as np
import tifffile

from fetch_fibers import CASES, paths


def read_block(directory, key):
    img, graph = paths(directory, key)
    try:
        block = tifffile.memmap(img, mode="r")
    except ValueError:
        block = tifffile.imread(img)
    z, y, x, s = (int(i) for i in CASES[key][0].split("_")[1:])
    if block.shape != (s, s, s) or block.dtype != np.uint8:
        raise ValueError("Expected the original uint8 TIFF crop")
    return block, graph, np.array([z, y, x], dtype=np.float64)


def tracks(nml, origin):
    """Yield undirected paths terminating at each branch, ignoring disconnected singletons."""
    xml = ET.parse(nml)
    for tree in xml.findall("thing"):
        nodes = {
            int(node.get("id")): np.array([float(node.get(a)) for a in "zyx"]) - origin
            for node in tree.findall("nodes/node")
        }
        links = defaultdict(set)
        for edge in tree.findall("edges/edge"):
            a, b = int(edge.get("source")), int(edge.get("target"))
            if a not in nodes or b not in nodes:
                raise ValueError("Broken edge in NML file")
            if a != b:
                links[a].add(b)
                links[b].add(a)
        viewed = set()
        for u in sorted(links):
            if len(links[u]) == 2:
                continue
            for v in sorted(links[u]):
                if (u, v) in viewed:
                    continue
                path = [u, v]
                viewed.add((u, v))
                viewed.add((v, u))
                while len(links[path[-1]]) == 2:
                    w = next(iter(links[path[-1]] - {path[-2]}))
                    if (path[-1], w) in viewed:
                        break
                    viewed.add((path[-1], w))
                    viewed.add((w, path[-1]))
                    path.append(w)
                xyz = np.asarray([nodes[i] for i in path])
                keep = np.r_[True, np.linalg.norm(np.diff(xyz, axis=0), axis=1) > 1.0e-6]
                if keep.sum() >= 2:
                    yield int(tree.get("id")), np.array(path)[keep], xyz[keep]


def runs(q, shape, pad=6):
    mask = np.all((q >= pad) & (q <= np.asarray(shape) - 1 - pad), axis=1)
    switches = np.diff(np.r_[False, mask, False].astype(int))
    return zip(np.flatnonzero(switches == 1), np.flatnonzero(switches == -1))


def arc(p):
    return np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]


def resample(p, s, d):
    return np.stack([np.interp(d, s, a) for a in p.T], axis=-1)


@dataclass
class Bridge:
    tree: int
    i: int
    j: int
    clicks: np.ndarray

    @property
    def length(self):
        return float(np.linalg.norm(self.clicks[-1] - self.clicks[0]))


def windows(nml, origin, shape, span=80, margin=6, mininterior=2):
    """Non-overlapping annotation edges. Length is chosen with no knowledge of CT intensities."""
    for tree, ids, q in tracks(nml, origin):
        for i, end in runs(q, shape, margin):
            while i + mininterior + 1 < end:
                d = np.linalg.norm(q[i:end] - q[i], axis=1)
                ok = np.where(
                    (d >= span * 0.80) & (d <= span * 1.20) & (np.arange(end - i) > mininterior)
                )[0]
                if not len(ok):
                    i += 1
                    continue
                j = i + int(ok[np.argmin(np.abs(d[ok] - span))])
                yield Bridge(tree, int(ids[i]), int(ids[j]), q[i : j + 1].copy())
                i = j
