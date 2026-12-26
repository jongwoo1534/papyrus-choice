"""Local scalar CT input and a portable, no-network review document."""

from __future__ import annotations

import base64
import csv
import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import tifffile
from scipy.ndimage import map_coordinates

from . import Bridge, Settings, __version__

MAX_SPANS = 64
CSV_HEAD = ("id", "x1", "y1", "z1", "x2", "y2", "z2")
AUTO_SIZE = 256 * 2**20


@dataclass(frozen=True)
class Pair:
    """id and two input-array XYZ positions, in voxels."""

    key: str
    start: np.ndarray
    end: np.ndarray

    def __post_init__(self):
        if not isinstance(self.key, str) or re.fullmatch(r"[A-Za-z0-9_-]{1,40}", self.key) is None:
            raise ValueError("Use short alphanumeric IDs, underscores or hyphens")
        for name in ["start", "end"]:
            coord = np.asarray(getattr(self, name), dtype=np.float64)
            if coord.shape != (3,) or not np.isfinite(coord).all():
                raise ValueError("Expected 3 finite XYZ coordinates")
            object.__setattr__(self, name, coord)


def volume(path):
    """Only use trusted, local, numeric scalar ZYX arrays at base resolution."""
    f = Path(path)
    if f.is_dir():
        try:
            import zarr
        except ImportError as exc:
            raise ImportError("For a Zarr v2 array install requirements-zarr.txt") from exc
        if not (f / ".zarray").is_file():
            raise ValueError(
                "Pass the numeric Zarr v2 array folder (e.g. volume.zarr/0), not a group"
            )
        arr = zarr.open_array(str(f), mode="r")
    elif f.suffix.lower() in (".tiff", ".tif"):
        with tifffile.TiffFile(f) as tif:
            first = tif.series[0]
            if len(first.shape) != 3 or first.axes not in ("ZYX", "QYX", "IYX"):
                raise ValueError("Expected single-channel ZYX multipage TIFF")
            size = int(np.prod(first.shape)) * first.dtype.itemsize
        try:
            arr = tifffile.memmap(f, mode="r")
        except ValueError:
            if size > AUTO_SIZE:
                raise ValueError("Use uncompressed TIFF, a smaller crop or a Zarr v2 base array")
            arr = tifffile.imread(f)
    else:
        raise ValueError("Use a .tif/.tiff stack or the folder of a local Zarr v2 array")
    if arr.ndim != 3 or min(arr.shape) < 3 or np.dtype(arr.dtype).kind not in "iuf":
        raise ValueError("Expected a numeric 3D ZYX volume")
    return arr


def pairs_csv(path):
    with open(path, "r", newline="", encoding="utf-8-sig") as f:
        reader = csv.reader(f)
        if tuple(next(reader, [])) != CSV_HEAD:
            raise ValueError("Required CSV header: " + ",".join(CSV_HEAD))
        items = []
        for row in reader:
            if len(row) != len(CSV_HEAD):
                raise ValueError("Invalid endpoint row")
            items.append(Pair(row[0], row[1:4], row[4:7]))
            if len(items) > MAX_SPANS:
                raise ValueError(f"Split the CSV into batches of at most {MAX_SPANS}")
    return items


def pairs_vc3d(path, origin, first=0, count=8):
    """Accept existing VC3D control points without using existing interpolated lines."""
    obj = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    if obj.get("type", "vc3d_fiber") != "vc3d_fiber" or obj.get("version", 1) not in (1, 3, 4):
        raise ValueError("Expected VC3D fiber JSON, version 1, 3 or 4")
    pts = obj.get("control_points")
    if not isinstance(pts, list) or not 0 <= first < len(pts) - 1 or not 1 <= count <= MAX_SPANS:
        raise ValueError("Select a nonempty run of at most 64 adjacent control pairs")
    result = []
    for i in range(first, min(first + count, len(pts) - 1)):
        if isinstance(pts[i], dict) and "gap" in pts[i].get("segment_to_next", {}).get("tags", []):
            raise ValueError(f"Span {i} is marked as a gap. Choose a different run of controls.")
        cs = pts[i : i + 2]
        if obj.get("version", 1) > 1:
            cs = [v["position"] for v in cs]
        xyz = np.asarray(cs, dtype=float)
        if xyz.shape != (2, 3):
            raise ValueError("Expected two XYZ positions")
        result.append(Pair(f"span-{i:04d}", *(xyz - origin)))
    return result


def as_xyz(value):
    v = np.asarray(value, dtype=float)
    if v.shape != (3,) or not np.all(np.isfinite(v)):
        raise ValueError("Origin must contain three finite XYZ coordinates")
    return v


def solve(array, pair, config=Settings()):
    """Read a small box from a local TIFF or Zarr. Never cast the whole array."""
    anchors = np.stack([pair.start, pair.end])[:, ::-1]
    shape = np.asarray(array.shape)
    if np.any(anchors < 0) or np.any(anchors > shape - 1):
        raise ValueError("Anchor outside input. Use local XYZ clicks or check --origin")
    if not 8 <= np.linalg.norm(anchors[1] - anchors[0]) <= 220:
        raise ValueError("Anchor pair must be 8 to 220 voxels apart")
    radius = int(np.ceil(np.sqrt(2.0) * config.radius)) + 2
    low = np.maximum(np.floor(anchors.min(0)).astype(int) - radius, 0)
    stop = np.minimum(np.ceil(anchors.max(0)).astype(int) + radius + 1, shape)
    crop = array[tuple(slice(int(x), int(y)) for x, y in zip(low, stop))]
    br = Bridge(crop, anchors[0] - low, anchors[1] - low, config)
    br.display_tiles = display_pixels(crop, br)
    return br, low[::-1]


def display_pixels(image, model):
    """Robust display window on the original samples, separate from the flow input."""
    baseline = model.a + model.d[:, None] * model.frame[0]
    offsets = model.grid @ model.frame[1:]
    u = (baseline[:, None, :] + offsets[None, :, :]).transpose(2, 0, 1)
    raw = map_coordinates(
        image, u, order=1, prefilter=False, mode="nearest", output=np.float32
    ).reshape(model.tiles.shape)
    lo, hi = np.percentile(raw[~model.outside], [0.3, 99.7])
    if hi - lo < 1.0e-6:
        return np.full(raw.shape, 127, dtype=np.uint8)
    return np.rint((raw - lo) * 248.0 / (hi - lo) + 4.0).clip(0.0, 255.0).astype(np.uint8)


def to_record(model, base_xyz):
    p = model.choices()
    k = p.cut.station
    a = p.cut.direction

    def local(path):
        return ((path - model.a) @ model.frame[1:].T).round(6).tolist()

    def world(path):
        return ((path[:, ::-1] + base_xyz).round(6)).tolist()

    return {
        "pixels": base64.b64encode(model.display_tiles.tobytes()).decode("ascii"),
        "mask": base64.b64encode(
            np.packbits(model.outside.ravel(), bitorder="little").tobytes()
        ).decode("ascii"),
        "n": model.n,
        "lengths": model.d.round(5).tolist(),
        "axis": a.round(9).tolist(),
        "threshold": p.cut.threshold,
        "cut": int(k),
        "priority": float(p.cut.expected_gain),
        "gap": p.gap,
        "mass": p.probability_a,
        "points": {
            name: dict(rc=local(path), xyz=world(path))
            for name, path in [("C", p.center), ("A", p.left), ("B", p.right)]
        },
    }


def records(array, pairs, origin=(0, 0, 0), synthetic=False, rank="impact"):
    if rank not in ("impact", "gap"):
        raise ValueError("Rank with impact or gap")
    origin = as_xyz(origin)
    if not 1 <= len(pairs) <= MAX_SPANS:
        raise ValueError(f"Expected between 1 and {MAX_SPANS} pairs")
    if len({p.key for p in pairs}) != len(pairs):
        raise ValueError("Each pair must have its own unique ID")
    cases = []
    for pair in pairs:
        try:
            model, offset = solve(array, pair)
            r = to_record(model, origin + offset)
        except (ValueError, ArithmeticError) as exc:
            raise ValueError(f"{pair.key}: {exc}") from exc
        r["id"] = pair.key
        cases.append(r)
    field = "priority" if rank == "impact" else "gap"
    cases.sort(key=lambda x: -x[field])
    info = {"version": __version__, "synthetic": bool(synthetic), "cases": cases}
    if rank != "impact":
        info["ranking"] = rank
    info["batch"] = hashlib.sha256(
        json.dumps(info, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()[:24]
    return info


def html(data):
    template = Path(__file__).with_name("view.html").read_text(encoding="utf-8")
    if data.get("ranking") == "gap":
        template = template.replace("by predicted effect", "by candidate separation")
    obj = json.dumps(data, separators=(",", ":"), ensure_ascii=True, allow_nan=False).replace(
        "<", r"\u003c"
    )
    if template.count("@@PAYLOAD@@") != 1:
        raise ValueError("Check the HTML template")
    return template.replace("@@PAYLOAD@@", obj)


def write_new(path, body):
    dest = Path(path)
    with dest.open("x", encoding="utf-8", newline="\n") as f:
        f.write(body)
