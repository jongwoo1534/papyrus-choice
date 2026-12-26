"""Optional validation with an existing local Vesuvius vc3d_fiber_format reader."""

import json
from argparse import ArgumentParser
from pathlib import Path

from vc3d_fiber_format import parse_vc3d_fiber_format


def validate(item):
    obj = json.loads(Path(item).read_text(encoding="utf-8"))
    fiber = parse_vc3d_fiber_format(obj)
    if fiber.version != 4 or fiber.generation != 1:
        raise ValueError("Expected a new v4 proposal")
    points = fiber.line_points_xyz
    controls = fiber.control_points_xyz
    if (
        len(points) < 2
        or len(controls) < 2
        or (points[0], points[-1]) != (controls[0], controls[-1])
    ):
        raise ValueError("Expected exact, fixed controls")
    rest = iter(points)
    if not all(item in rest for item in controls):
        raise ValueError("An interior control point is absent or out of order")
    if not all(x is None for x in fiber.control_point_segments):
        raise ValueError("Unexpected native provenance")
    if (
        list(map(list, points)) != obj["line_points"]
        or fiber.metadata.get("papyrus_choice") != obj["papyrus_choice"]
    ):
        raise ValueError("Reader lost geometry or proposal metadata")
    return len(points)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("files", type=Path, nargs="+")
    opt = parser.parse_args()
    sizes = [validate(f) for f in opt.files]
    print("Parsed", len(sizes), "proposals and checked", sum(sizes), "line vertices")


if __name__ == "__main__":
    main()
