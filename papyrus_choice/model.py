"""Conditional papyrus paths and a single two-way review question.

All inputs and outputs are ZYX in array index units. A transverse offset has
components on the last two rows of the frame. This module does not load
annotations, expected answers or a trained model.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates
from scipy.sparse import csr_matrix

F = np.float32


@dataclass(frozen=True)
class Settings:
    step: float = 2.4
    radius: int = 22
    window: int = 11
    sigma: float = 0.66
    contrast: float = 0.17
    modes: int = 3
    sides: int = 8
    minority: float = 0.155
    guard: float = 0.18


@dataclass
class Cut:
    station: int
    direction: np.ndarray
    threshold: float
    expected_gain: float
    probability_a: float


@dataclass
class Paths:
    center: np.ndarray
    left: np.ndarray
    right: np.ndarray
    gap: float
    probability_a: float
    cut: Cut


def orthogonal_frame(a, b):
    delta = b - a
    length = np.linalg.norm(delta)
    e0 = delta / length
    e1 = np.eye(3)[np.argmin(np.abs(e0))]
    e1 -= e0 * np.dot(e1, e0)
    e1 /= np.linalg.norm(e1)
    return np.stack([e0, e1, np.cross(e0, e1)])


def tube(volume, a, b, radius, step):
    frame = orthogonal_frame(a, b)
    length = float(np.linalg.norm(b - a))
    d = np.linspace(0.0, length, max(int(round(length / step)), 4) + 1)
    x = np.arange(-radius, radius + 1)
    coords = (
        a[:, None, None, None]
        + frame[0, :, None, None, None] * d[None, :, None, None]
        + frame[1, :, None, None, None] * x[None, None, :, None]
        + frame[2, :, None, None, None] * x[None, None, None, :]
    )
    values = map_coordinates(volume, coords, order=1, prefilter=False, output=F, mode="nearest")
    outside = np.any(
        (coords < 0.0) | (coords > (np.array(volume.shape) - 1)[:, None, None, None]), axis=0
    )
    if not np.isfinite(values).all():
        raise ValueError("Nonfinite CT samples")
    z = (values - values.mean()) / max(float(values.std()), 1.0e-5)
    tiles = np.clip(128.0 + 48.0 * z, 0, 255).astype("uint8")
    # The apparent first and last planes may be fractionally outside by numerical roundoff.
    outside[0, radius, radius] = outside[-1, radius, radius] = False
    return frame, d, tiles, outside


def flow_fields(tiles, window):
    def pair(x, y):
        reg = cv2.calcOpticalFlowFarneback(x, y, None, 0.5, 2, window, 4, 5, 1.1, 0)
        return reg[..., ::-1]  # OpenCV XY to transverse row,column.

    f = np.array([pair(left, right) for left, right in zip(tiles, tiles[1:])])
    b = np.array([pair(right, left) for left, right in zip(tiles, tiles[1:])])
    return f, b


def maps(flow):
    """One row per source pixel, four bilinear weights to sample the next plane."""
    steps, n = flow.shape[:2]
    pixels = n * n
    lattice = np.mgrid[:n, :n].transpose(1, 2, 0).astype(F)
    points = (flow + lattice[None]).clip(0, n - 1.0001).reshape(steps, -1, 2)
    ij = points.astype(np.int32)
    base = ij[:, :, 0] * n + ij[:, :, 1]
    delta = points - ij.astype(F)
    u, v = delta[:, :, 0], delta[:, :, 1]
    idx = np.stack((base, base + 1, base + n, base + n + 1), axis=-1)
    values = np.stack(((1 - u) * (1 - v), (1 - u) * v, u * (1 - v), u * v), axis=-1)
    starts = np.arange(pixels + 1, dtype=np.int32) * 4
    return [
        csr_matrix((w.ravel(), i.ravel(), starts), shape=(pixels, pixels))
        for w, i in zip(values, idx)
    ]


def emission(tiles, outside, strength):
    # Mild preference for strand-sized bright structure, clipped against inclusions.
    x = tiles.astype(F)
    z = (x - x.mean()) / max(float(x.std()), 1.0e-5)
    core = gaussian_filter(z, (0.35, 1.05, 1.05))
    surround = gaussian_filter(z, (0.55, 4.0, 4.0))
    score = 1.4 * np.tanh((core - 0.68 * surround) / 1.12)
    return np.where(outside, 0.0, np.exp(strength * score)).reshape(len(x), -1).astype(F)


@lru_cache(maxsize=16)
def selectors(n, sides):
    # Half-voxel bins permit a vectorized sweep over multiple question directions.
    grid = np.mgrid[:n, :n].reshape(2, -1).T.astype(F) - (n // 2)
    angles = np.arange(sides) * np.pi / sides
    axes = np.stack([np.cos(angles), np.sin(angles)], axis=1)
    count = 4 * n + 1
    bins = np.floor(2.0 * (axes @ grid.T) + 1e-7).astype(np.int32) + count // 2
    groups = (bins + count * np.arange(sides)[:, None]).ravel()
    cols = np.tile(np.arange(n * n), sides)
    rule = csr_matrix((np.ones(len(cols), F), (groups, cols)), shape=(sides * count, n * n))
    return grid, axes, bins, rule, count


class Bridge:
    """Bounded two-click inference. Only small planes normal to the chord are sampled."""

    def __init__(self, volume, start, end, config=Settings()):
        self.opt = config
        if getattr(volume, "ndim", None) != 3 or min(volume.shape) < 3:
            raise ValueError("Expected a 3D ZYX image")
        self.a = np.asarray(start, dtype=float)
        self.b = np.asarray(end, dtype=float)
        for q in [self.a, self.b]:
            if (
                q.shape != (3,)
                or not np.all(np.isfinite(q))
                or np.any(q < 0)
                or np.any(q > np.asarray(volume.shape) - 1)
            ):
                raise ValueError("Both anchors must lie inside the volume")
        length = float(np.linalg.norm(self.b - self.a))
        if not 8 <= length <= 220:
            raise ValueError("Use anchors 8 to 220 voxels apart")
        if not (
            6 <= config.radius <= 40
            and 1 <= config.step <= 6
            and 1 <= config.modes <= 10
            and 1 <= config.sides <= 24
            and 0 < config.minority < 0.5
            and 0 <= config.guard < 0.5
            and 0.1 <= config.sigma <= 1.4
            and 0 <= config.contrast <= 1
            and 3 <= config.window <= 41
        ):
            raise ValueError("Unsupported model settings")
        self.frame, self.d, self.tiles, self.outside = tube(
            volume, self.a, self.b, config.radius, config.step
        )
        self.n = 2 * config.radius + 1
        self.grid, self.axes, self.bins, self.rule, self.ncuts = selectors(self.n, config.sides)
        self.fwd, self.rev = flow_fields(self.tiles, config.window)
        self.fmaps = maps(self.fwd)
        self.rmaps = maps(self.rev)
        self.obs = emission(self.tiles, self.outside, config.contrast)
        self.count = len(self.d)
        phases = (
            np.arange(self.count)[:, None]
            * np.arange(1, config.modes + 1)[None, :]
            * np.pi
            / (self.count - 1)
        )
        self.basis = (np.sin(phases) * np.sqrt(2 / (self.count - 1))).astype(F)
        self.forward = self.messages(1)
        self.reverse = self.messages(-1)
        self.mass, self.xy, self.scores, self.cuts = self.sweep()
        self.center = self.to_world(self.xy)
        self.variance = np.maximum(0.0, self.mass @ (self.grid**2).sum(1) - (self.xy**2).sum(1))
        self.mid = self.count // 2
        self.valid = np.flatnonzero(
            (self.d >= length * config.guard) & (self.d <= length * (1.0 - config.guard))
        )
        if len(self.valid) == 0:
            self.valid = np.array([self.mid])
        self.at = int(self.valid[self.scores[self.valid].argmax()])
        self.peak = int(self.valid[self.variance[self.valid].argmax()])

    def to_world(self, position):
        return self.a + np.column_stack((self.d, position)) @ self.frame

    def blur(self, x):
        out = cv2.GaussianBlur(
            x.reshape(self.n, self.n, -1), (5, 5), self.opt.sigma, borderType=cv2.BORDER_CONSTANT
        )
        return out.reshape(x.shape)

    def transfer(self, x, j, step):
        # T = (G A^T + B G)/2 for column mass. Reverse is the exact transpose.
        a, b = self.fmaps[j], self.rmaps[j]
        if step < 0:
            a, b = b, a
        return F(0.5) * (self.blur(a.T @ x) + b @ self.blur(x))

    def messages(self, step):
        # Channel zero holds unnormalized mass. Others carry weighted partial
        # sums of path coordinates in a few low-frequency temporal modes.
        n = len(self.grid)
        z = np.zeros((self.count, n, 1 + 2 * self.opt.modes), dtype=F)
        start = 0 if step > 0 else self.count - 1
        end = self.count if step > 0 else -1
        z[start, n // 2, 0] = 1.0
        for i in range(start + step, end, step):
            x = self.transfer(z[i - step], min(i - step, i), step)
            x *= self.obs[i, :, None]
            total = x[:, 0].sum()
            if total < 1.0e-20:
                raise ArithmeticError("No intensity support near a boundary")
            x /= total
            here = (self.grid[:, None, :] * self.basis[i, :, None]).reshape(n, -1)
            x[:, 1:] += x[:, :1] * here
            z[i] = x
        return z

    def marginal_moments(self, t):
        # Both messages include the current station. Divide out its emission and
        # subtract the repeated contribution to the position sum once.
        left = self.forward[t]
        right = self.reverse[t]
        scale = 1 / np.maximum(self.obs[t], F(1.0e-25))
        z = left[:, 0] * right[:, 0]
        norm = (scale * z).sum()
        if norm < 1.0e-24:
            raise ArithmeticError("No posterior path connects the two anchors")
        scale /= norm
        weight = scale * z
        signal = (self.grid[:, None, :] * self.basis[t, :, None]).reshape(len(z), -1)
        first = scale[:, None] * (
            left[:, :1] * right[:, 1:] + right[:, :1] * left[:, 1:] - z[:, None] * signal
        )
        return weight, first

    def sweep(self):
        cuts = []
        mass = []
        scores = []
        for t in range(self.count):
            w, first = self.marginal_moments(t)
            # Covariance of each modal sum with each side of each candidate cut.
            first -= w[:, None] * first.sum(axis=0)
            z = np.column_stack((w, first))
            accum = np.cumsum(
                (self.rule @ z).reshape(self.opt.sides, self.ncuts, -1), axis=1, dtype=np.float64
            )
            q = accum[:, :, 0]
            valid = (q >= self.opt.minority) & (q <= 1.0 - self.opt.minority)
            gains = (
                np.sum(accum[:, :, 1:] ** 2, axis=2)
                / np.maximum(q * (1 - q), 0.001)
                / (self.count - 1)
            )
            gains[~valid] = -1.0
            idx = int(gains.argmax())
            m, k = divmod(idx, self.ncuts)
            val = max(float(gains[m, k]), 0.0)
            cuts.append((m, k))
            mass.append(w)
            scores.append(val)
        mass = np.array(mass)
        return mass, mass @ self.grid, np.array(scores), cuts

    def conditioned(self, station, mask):
        """Exact mean path conditioned on a yes/no event in a single CT plane."""
        x = np.array(self.xy)
        here = self.mass[station] * mask
        prob = here.sum()
        if not 0.0 < prob < 1.0:
            raise ValueError("No two-way choice at this plane")
        x[station] = (here @ self.grid) / prob
        for step in (1, -1):
            past, future = (
                (self.forward, self.reverse) if step > 0 else (self.reverse, self.forward)
            )
            q = past[station, :, 0] * mask
            for i in range(station + step, self.count if step > 0 else -1, step):
                q = self.transfer(q, min(i, i - step), step)
                density = q * future[i, :, 0]
                total = density.sum()
                if total <= 1.0e-28:
                    raise ArithmeticError("No conditional paths")
                x[i] = (density @ self.grid) / total
                q *= self.obs[i]
                q /= max(float(q.sum()), 1.0e-25)
        return self.to_world(x), float(prob)

    def choices(self, station=None):
        j = self.at if station is None else int(station)
        if not (0 < j < self.count - 1) or self.scores[j] <= 1.0e-10:
            raise ValueError("Manual inspection required. No supported two-way choice.")
        m, k = self.cuts[j]
        mask = self.bins[m] <= k
        path_a, q = self.conditioned(j, mask)
        path_b = (self.center - q * path_a) / (1.0 - q)
        cut = Cut(j, self.axes[m], (k - self.ncuts // 2 + 1) / 2.0, self.scores[j], q)
        return Paths(
            self.center, path_a, path_b, float(np.linalg.norm(path_a[j] - path_b[j])), q, cut
        )
