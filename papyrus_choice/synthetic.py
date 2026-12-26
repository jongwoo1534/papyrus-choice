"""Procedural volume for a self-contained, deliberately ambiguous exercise.

The artificial pair of ridges has no relationship to any Vesuvius data.
At the two ends only one ridge exists. It divides and rejoins, so even
a careful reader should consider declining if the intended branch is unknown.
"""

import numpy as np
from scipy.ndimage import gaussian_filter


def example(seed=47):
    rng = np.random.default_rng(seed)
    shape = (72, 76, 143)
    z, y, x = np.ogrid[tuple(slice(i) for i in shape)]
    t = (x - 20.0) / 102.0
    lift = np.sin(np.pi * t.clip(0.0, 1.0)) ** 2
    weave = np.sin(2 * np.pi * t) * 2
    cz = 34.0 + 2.3 * np.sin(np.pi * t) + weave
    cy = 36.0 + 3.0 * np.sin(np.pi * t)
    # Curved paper band and neighboring filaments, with through-plane texture.
    sheet = cz + 0.15 * (y - cy) + 0.004 * (y - cy) ** 2
    img = 36 + 35 * np.exp(-0.5 * ((z - sheet) / 2.2) ** 2)
    img += 24 * np.exp(-0.5 * ((z - sheet - 11.0) / 3.1) ** 2)
    for j in [-2, -1, 1, 2]:
        band = cy + j * 11.2 + 0.7 * np.sin(7 * t + 1.3 * j)
        img += 47.0 * np.exp(-0.5 * (((z - sheet) / 1.7) ** 2 + ((y - band) / 1.35) ** 2))
    sep = 3.85 * lift
    first = np.exp(-0.5 * (((z - cz - 0.25 * sep) / 1.45) ** 2 + ((y - cy - sep) / 1.5) ** 2))
    second = np.exp(-0.5 * (((z - cz + 0.25 * sep) / 1.45) ** 2 + ((y - cy + sep) / 1.55) ** 2))
    img += 94.0 * np.maximum(first, 0.99 * second)
    img += 20 * gaussian_filter(rng.standard_normal(shape), (1.25, 0.7, 1.1))
    img += rng.normal(0, 8.0, shape)
    return (
        img.clip(0.0, 255.0).astype(np.uint8),
        np.array([34.0, 36.0, 20.0]),
        np.array([34.0, 36.0, 122.0]),
    )
