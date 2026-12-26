"""Fetch only selected pairs from the official July 2025 Vesuvius Challenge fiber-skeletons collection."""

import argparse
import hashlib
import tempfile
from pathlib import Path
from urllib.request import Request, urlopen

URL = "https://dl.ash2txt.org/datasets/fiber-skeletons/Dataset001_sk-fibers-20250124/"
# 256 and 512 voxel blocks. Names follow the public listing. No weights, training code, logins or API keys.
CASES = {
    "s5-03997": ("s5_03997_01497_03997_256", "fibers_s5_03997z_01497y_03997x_256_v00"),
    "s5-07997": ("s5_07997_02997_05497_256", "fibers_s5_07997z_02997y_05497x_256_v01"),
    "s5-14997": ("s5_14997_01497_01497_256", "fibers_s5_14997z_01497y_01497x_256_v01"),
    "s1-00497a": ("s1_00497_01497_03997_256", "fibers_s1a_00497z_01497y_03997x_256_v00"),
    "s1-00497b": ("s1_00497_02497_02997_256", "fibers_s1a_00497z_02497y_02997x_256_v00"),
    "s1-00997": ("s1_00997_02497_02997_256", "fibers_s1a_00997z_02497y_02997x_256_v00"),
    "s1-08997": ("s1_08997_02997_02497_256", "fibers_s1a_08997z_02997y_02497x_256_v00"),
    "s1-10997": ("s1_10997_02997_02997_256", "fibers_s1a_10997z_02997y_02997x_256_v00"),
    "s5-06494": ("s5_06494_01994_03994_512", "fibers_s5_06494z_01994y_03994x_512_v03"),
    "s5-06994": ("s5_06994_00994_04994_512", "fibers_s5_06994z_00994y_04994x_512_v01"),
    "s5-07994": ("s5_07994_01994_05494_512", "fibers_s5_07994z_01994y_05494x_512_v01"),
}


def paths(folder, key):
    image, skel = CASES[key]
    return Path(folder) / (image + "_0000.tif"), Path(folder) / (skel + ".nml")


def digest(path):
    h = hashlib.sha256()
    with open(path, "rb") as fd:
        for b in iter(lambda: fd.read(65536), b""):
            h.update(b)
    return h.hexdigest()


def fetch(url, path, limit):
    if path.exists():
        return
    req = Request(
        url, headers={"User-Agent": "Papyrus research, VC fiber skeletons example downloader/0.1"}
    )
    temp = None
    try:
        with (
            urlopen(req, timeout=60) as r,
            tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f,
        ):
            temp = Path(f.name)
            if r.status != 200:
                raise RuntimeError(r.status)
            n = 0
            for b in iter(lambda: r.read(65536), b""):
                n += len(b)
                if n > limit:
                    raise ValueError("Larger than expected")
                f.write(b)
            if n != int(r.headers.get("content-length", n)):
                raise IOError("incomplete")
        if path.exists():
            raise FileExistsError(path)
        temp.replace(path)
    finally:
        if temp:
            temp.unlink(missing_ok=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("blocks", choices=sorted(CASES), nargs="+")
    parser.add_argument("--dir", default="data")
    args = parser.parse_args()
    Path(args.dir).mkdir(parents=True, exist_ok=True)
    for key in args.blocks:
        image, skel = paths(args.dir, key)
        for path, sub in [(skel, "nml/"), (image, "imagesTr/")]:
            fetch(URL + sub + path.name, path, 140 * 2**20)
            print(key, path.name, path.stat().st_size, digest(path), flush=True)
