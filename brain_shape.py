"""Where every neuron sits in the brain that brain_window.py draws.

Only geometry: numpy in, numpy out. Coordinates: x runs from the back of the head
(-1) to the front (+1), y up, z from one ear to the other.

The parts are placed where a real brain does a similar job, as a picture to
think with, not a claim that the network works like one:

- conv1 at the back (visual cortex), conv2 above it, conv3 in the lobe at the side,
  like the route pictures take through a real brain;
- the summary numbers and the layers after them in the front (planning);
- one patch per button on the motor strip, across the top;
- status numbers or sound just behind that strip, where touch arrives;
- an LSTM's memory deep inside, like the hippocampus.
"""

import numpy as np

# Half sizes along x, y, z.
CEREBRUM = np.array([1.0, 0.74, 0.62])
TEMPLE_CENTER, TEMPLE = np.array([0.14, -0.27, 0.40]), np.array([0.55, 0.21, 0.22])
CEREBELLUM_CENTER, CEREBELLUM = np.array([-0.60, -0.42, 0.0]), np.array([0.34, 0.21, 0.42])
VALUE_SPOT = np.array([0.12, 0.02, 0.0])


def _sphere(rng, count: int) -> np.ndarray:
    points = rng.normal(size=(count, 3))
    return points / np.linalg.norm(points, axis=1, keepdims=True)


def _folds(points: np.ndarray) -> np.ndarray:
    """0 in a groove to 1 on a ridge. Bands of a smooth random field wind around
    each other much like the folds of a brain."""
    rng = np.random.default_rng(4)
    field = np.zeros(len(points))
    for _ in range(14):
        wave = rng.normal(size=3) * 2.6
        field += np.sin(points @ wave + rng.uniform(0, 2 * np.pi))
    return np.abs(np.sin(field * 1.9))


def _cerebrum(rng, count: int):
    normal = _sphere(rng, count)
    points = normal * CEREBRUM
    points[:, 1] += 0.08 - 0.07 * points[:, 0]  # highest behind the middle
    low = points[:, 1] < -0.12
    points[low, 1] = -0.12 + (points[low, 1] + 0.12) * 0.35  # flat underneath
    side = np.where(points[:, 2] < 0, -1, 1)
    points *= 1 - 0.10 * np.exp(-((points[:, 2] / 0.07) ** 2))[:, None]  # the split between the halves
    points[:, 2] += 0.03 * side
    return points, normal


def _temples(rng, count: int):
    normal = _sphere(rng, count)
    points = normal * TEMPLE
    points[:, 1] -= 0.18 * points[:, 0]  # tips point down and forward
    side = rng.choice([-1, 1], count)
    points = points + TEMPLE_CENTER
    points[:, 2] *= side
    normal[:, 2] *= side
    keep = np.abs(points[:, 2]) > 0.26  # the inner side is hidden in the brain
    return points[keep], normal[keep]


def tissue(count: int = 50_000):
    """Points that only show the shape: positions, normals, brightness 0 to 1."""
    rng = np.random.default_rng(0)
    parts = []
    for points, normal in (_cerebrum(rng, count), _temples(rng, count // 4)):
        folds = _folds(points)
        parts.append((points * (0.965 + 0.035 * folds[:, None]), normal, 0.05 + 0.95 * folds**2))
    normal = _sphere(rng, count // 6)
    points = normal * CEREBELLUM
    parts.append((points + CEREBELLUM_CENTER, normal, 0.15 + 0.6 * np.abs(np.sin(points[:, 1] * 62)) ** 2))
    # The stem, running down and slightly back.
    down, turn = rng.uniform(0, 1, count // 12), rng.uniform(0, 2 * np.pi, count // 12)
    normal = np.stack([np.cos(turn), np.zeros_like(turn), np.sin(turn)], 1)
    middle = np.stack([-0.20 - 0.16 * down, -0.30 - 0.62 * down, np.zeros_like(down)], 1)
    parts.append((middle + normal * (0.13 - 0.05 * down)[:, None], normal, np.full(len(down), 0.35)))
    return tuple(np.concatenate(column) for column in zip(*parts))


def _in_patches(points: np.ndarray, patches: int) -> np.ndarray:
    """An order for points in which every run of len(points) / patches of them is
    one compact patch: first strips from back to front, then cuts around the head."""
    strips = max(1, round(patches**0.5))
    around = np.arctan2(points[:, 1], np.abs(points[:, 2]))
    size = len(points) // patches
    per_strip = np.array_split(np.arange(patches), strips)
    by_x, order, start = np.argsort(points[:, 0]), [], 0
    for strip in per_strip:
        chosen = by_x[start:start + len(strip) * size]
        order.append(chosen[np.argsort(around[chosen])])
        start += len(strip) * size
    return np.concatenate(order)


def _region(name: str, points: np.ndarray, temple: bool) -> np.ndarray:
    x, y = points[:, 0], points[:, 1]
    if temple:
        return np.full(len(x), name == "conv3")
    low_edge = y > -0.13
    return low_edge & {
        "conv1": x < -0.36,
        "conv2": (x > -0.32) & (x < 0.02),
        "conv3": np.zeros(len(x), bool),
        "senses": (x > 0.05) & (x < 0.13),
        "buttons": (x > 0.17) & (x < 0.30) & (y > 0.05),
        "summary": (x > 0.35) & (x < 0.72),
        "thought1": (x > 0.75) & (y > 0.10),
        "thought2": (x > 0.75) & (y <= 0.06),
    }[name]


def place(name: str, shape: tuple[int, ...]):
    """Positions and normals for a layer, in the order of its flattened values.

    A conv layer (channels, height, width) gets one patch per channel, half of
    them on each side, and inside a patch the dots keep the picture's layout
    roughly. Other layers get one dot per number, alternating sides."""
    rng = np.random.default_rng(sum(name.encode()))
    count = int(np.prod(shape))
    if name == "memory":
        points = _sphere(rng, count) * rng.uniform(0.3, 1, (count, 1)) ** (1 / 3) * [0.26, 0.09, 0.07]
        points[:, 1] += 0.5 * points[:, 0] ** 2 - 0.08
        points[:, 2] += np.where(np.arange(count) % 2, 0.26, -0.26)
        return points, np.zeros_like(points)
    temple = name == "conv3"
    points, normal = (_temples if temple else _cerebrum)(rng, max(60_000, count * 14))
    folds = _folds(points)
    keep = _region(name, points, temple) & (folds > 0.35)
    points = (points * (0.975 + 0.035 * folds[:, None]))[keep]
    normal = normal[keep]
    channels = shape[0] if len(shape) == 3 else count
    size = count // channels
    out_points, out_normal = np.zeros((count, 3)), np.zeros((count, 3))
    for side in (0, 1):
        here = np.flatnonzero((points[:, 2] > 0) == bool(side))
        mine = np.arange(side, channels, 2)
        if not len(mine):
            continue
        here = here[: len(mine) * size]
        assert len(here) == len(mine) * size, f"not enough room for {name}"
        here = here[_in_patches(points[here], len(mine))].reshape(len(mine), size)
        for channel, spots in zip(mine, here):
            if len(shape) == 3:
                spots = _like_picture(points[spots], spots, *shape[1:])
            out_points[channel * size:(channel + 1) * size] = points[spots]
            out_normal[channel * size:(channel + 1) * size] = normal[spots]
    return out_points, out_normal


def _like_picture(points, spots, height: int, width: int) -> np.ndarray:
    """spots reordered so that dot (row, column) sits up/down and left/right in
    its patch like the pixel it looks at. Seen from the left ear."""
    around = np.arctan2(points[:, 1], np.abs(points[:, 2]))
    rows = np.argsort(-around).reshape(height, width)
    rows = np.take_along_axis(rows, np.argsort(-points[rows, 0], axis=1), axis=1)
    return spots[rows.ravel()]


def button_patches(count: int, dots: int = 70):
    """One patch of dots per button, from the top of the motor strip down, on
    both sides. Returns positions, normals and the button each dot belongs to."""
    rng = np.random.default_rng(1)
    points, normal = _cerebrum(rng, 60_000)
    folds = _folds(points)
    keep = _region("buttons", points, False)
    points, normal = (points * (0.975 + 0.035 * folds[:, None]))[keep], normal[keep]
    around = np.arctan2(points[:, 1], np.abs(points[:, 2]))
    edges = np.linspace(around.max(), around.min(), count + 1)
    gap = 0.12 * (edges[0] - edges[1])
    chosen, button = [], []
    for i in range(count):
        inside = np.flatnonzero((around < edges[i] - gap) & (around > edges[i + 1] + gap))[: 2 * dots]
        chosen.append(inside)
        button.append(np.full(len(inside), i))
    chosen = np.concatenate(chosen)
    return points[chosen], normal[chosen], np.concatenate(button)
