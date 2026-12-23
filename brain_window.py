"""The window of watch.py --brain: draws the agent's network as a brain.

Runs in a process of its own (started by brain_view.py), so no PyTorch here.
Every step brings what each layer put out; the window plays that as a wave from
the eyes to the buttons, and lets it fade until the next one.

What is real: each coloured dot is one neuron, as bright as what it just
put out (compared with the strongest in its layer lately; only the buttons are
patches of dots, lit by their probability). The threads are the neurons that
pushed hardest for the chosen button. What is only for looks: the grey brain, where
each layer sits in it (brain_shape.py), and the speed of the wave.

Drag with the mouse to turn it.
"""

import ctypes
import os
import sys
import time

import cv2
import numpy as np
import pygame

import brain_shape

BACKGROUND = np.array([7, 8, 16], np.float32)
TISSUE = np.array([88, 100, 140], np.float32)
WHITE = (232, 236, 246)
QUIET = (140, 148, 170)
# In signal order: color, dot radius, name in the window. "senses" is named by its input.
LAYERS = {
    "conv1": ((70, 140, 255), 1, "Layer 1: first look"),
    "senses": ((255, 120, 190), 4, "Status numbers"),
    "conv2": ((40, 205, 225), 1, "Layer 2: small shapes"),
    "conv3": ((70, 225, 130), 1, "Layer 3: bigger shapes"),
    "summary": ((255, 200, 70), 2, "Summary"),
    "memory": ((190, 130, 255), 3, "Memory"),
    "thought1": ((255, 165, 60), 4, "Thinking 1"),
    "thought2": ((255, 130, 60), 4, "Thinking 2"),
    "buttons": ((255, 85, 85), 3, "Buttons"),
}
VALUE_COLOR = (225, 120, 255)
SENSE_DOTS = 128  # a step of sound has thousands of samples; draw the loudest per stretch

WAVE_SECONDS = 0.07  # from the eyes to the buttons; a step takes 0.11
GLIDE_SECONDS = 0.035  # how quickly a dot moves to its new brightness
PANEL = 178  # pixels at the bottom for the eyes and the buttons
FPS = 30


def turned(points: np.ndarray, yaw: float, pitch: float) -> np.ndarray:
    """Rotated so that x points right, y up and z towards the viewer. At yaw 0 the
    brain faces left, where the game is."""
    x, y, z = points[:, 0], points[:, 1], points[:, 2]
    cos, sin = np.cos(yaw), np.sin(yaw)
    right, near = -x * cos + z * sin, -x * sin - z * cos
    cos, sin = np.cos(pitch), np.sin(pitch)
    return np.stack([right, y * cos - near * sin, y * sin + near * cos], 1)


def disc(radius: int) -> np.ndarray:
    """(x, y, weight) of the pixels in a round dot, softer at the edge."""
    y, x = np.mgrid[-radius:radius + 1, -radius:radius + 1]
    weight = np.clip(radius + 0.5 - np.hypot(x, y), 0, 1)
    if radius == 1:
        weight *= 0.75
    return np.stack([x.ravel(), y.ravel(), weight.ravel()], 1)[weight.ravel() > 0.05]


class Dots:
    """Adds up the light of many round dots on a black picture."""

    def __init__(self, width: int, height: int):
        self.width, self.height = width, height
        self.pixels, self.weights, self.colors = [], [], []

    def add(self, column, row, light, color, radius: int) -> None:
        column, row = np.rint(column).astype(np.int32), np.rint(row).astype(np.int32)
        for dx, dy, weight in disc(radius):
            x, y = column + int(dx), row + int(dy)
            inside = (x >= 0) & (x < self.width) & (y >= 0) & (y < self.height)
            self.pixels.append((y * self.width + x)[inside])
            self.weights.append((light * weight)[inside])
            self.colors.append(color)

    def picture(self) -> np.ndarray:
        """(height, width, color channels), or without channels if there is only one."""
        pixels = np.concatenate(self.pixels)
        channels = []
        for channel in range(len(self.colors[0])):
            light = np.concatenate([w * color[channel] for w, color in zip(self.weights, self.colors)])
            total = np.bincount(pixels, light, minlength=self.width * self.height)
            channels.append(total.reshape(self.height, self.width).astype(np.float32))
        return cv2.merge(channels) if len(channels) > 1 else channels[0]


class Brain:
    """The picture without the panel: positions, brightness and threads."""

    def __init__(self, shapes: dict[str, tuple[int, ...]], buttons: int, size: tuple[int, int]):
        self.width, self.height = size
        self.scale = min(self.width / 2.45, self.height / 2.15)
        self.tissue, self.tissue_normal, self.tissue_light = brain_shape.tissue()
        self.names = [name for name in LAYERS if name in shapes]
        self.spots, self.normals, self.shown, self.goal, self.peak = {}, {}, {}, {}, {}
        for name in self.names:
            if name == "buttons":
                spots, normals, self.button_of = brain_shape.button_patches(buttons)
            else:
                shape = shapes[name]
                if name == "senses":
                    shape = (min(SENSE_DOTS, shape[0]),)
                spots, normals = brain_shape.place(name, shape)
            self.spots[name], self.normals[name] = spots, normals
            self.shown[name] = np.zeros(len(spots), np.float32)
            self.goal[name] = np.zeros(len(spots), np.float32)
            self.peak[name] = 1e-6
        self.threads: list[tuple] = []
        self.old_threads: list[tuple] = []
        self.value_shown = self.value_goal = 0.0
        self.value_range = None
        self.arrived = -10.0
        self.last_draw = 0.0

    def receive(self, step: dict, probabilities: np.ndarray, now: float) -> None:
        for name in self.names:
            if name == "buttons":
                self.goal[name] = probabilities[self.button_of]
                continue
            strength = np.abs(step["values"][name]).ravel().astype(np.float32)
            if len(strength) > len(self.goal[name]):
                strength = np.array([part.max() for part in np.array_split(strength, len(self.goal[name]))])
            # The strongest lately; falls slowly, so a quiet moment looks quiet.
            self.peak[name] = max(np.percentile(strength, 99.7), 0.99 * self.peak[name], 1e-6)
            self.goal[name] = np.minimum(strength / self.peak[name], 1.0)
        self.old_threads, self.threads = self.threads, []
        for below, start, above, end in step["threads"]:
            if below == "senses":
                start = start * len(self.goal[below]) // step["values"][below].size
            if above == "buttons":  # any dot of the button's patch
                patch = np.flatnonzero(self.button_of == step["action"])
                end = patch[np.arange(len(start)) * 7 % len(patch)]
            self.threads.append((below, start, above, end))
        if step["expected"] is not None:
            low, high = self.value_range or (step["expected"], step["expected"])
            self.value_range = low, high = min(low, step["expected"]), max(high, step["expected"])
            self.value_goal = (step["expected"] - low) / max(high - low, 1e-6)
        self.arrived = now

    def _on_screen(self, points):
        """Pixel columns and rows, and closeness, of already turned points."""
        zoom = self.scale * (1 + 0.16 * points[:, 2])  # a little perspective
        return self.width * 0.5 + points[:, 0] * zoom, self.height * 0.50 - points[:, 1] * zoom

    def draw(self, now: float, yaw: float, pitch: float) -> np.ndarray:
        """(height, width, 3) colors, uint8."""
        age, passed = now - self.arrived, min(now - self.last_draw, 0.2)
        self.last_draw = now
        dots = Dots(self.width, self.height)

        def add(spots, light, color, radius):
            dots.add(*self._on_screen(spots), light, color, radius)

        def facing(normals, back):
            """1 for the side towards us, back for the far side, which shines through."""
            towards = turned(normals, yaw, pitch)[:, 2]
            return back + (1 - back) * np.clip(towards * 2 + 0.4, 0, 1)

        placed = {}
        for i, name in enumerate(self.names):
            color, radius, _ = LAYERS[name]
            color = np.array(color, np.float32)
            jump = np.zeros_like(self.goal[name])
            if age >= WAVE_SECONDS * i / len(self.names):
                jump = self.goal[name] - self.shown[name]
                self.shown[name] += jump * (1 - np.exp(-passed / GLIDE_SECONDS))
            light = self.shown[name]
            placed[name] = spots = turned(self.spots[name], yaw, pitch)
            near = facing(self.normals[name], 0.22) if self.normals[name].any() else np.ones(len(light))
            add(spots, (0.10 + 1.0 * light**1.3) * near, color, radius)
            flash = np.clip(jump, 0, 1) * near  # just waking up: white for a moment
            awake = flash > 0.12
            if awake.any():
                add(spots[awake], 0.35 * flash[awake], np.array([255, 255, 255], np.float32), radius)

        if self.value_range is not None:
            self.value_shown += (self.value_goal - self.value_shown) * (1 - np.exp(-passed / 0.15))
            ball = turned(brain_shape.VALUE_SPOT + VALUE_BALL, yaw, pitch)
            add(ball, np.full(len(ball), 0.08 + 0.9 * self.value_shown), np.array(VALUE_COLOR, np.float32), 1)

        picture = dots.picture()

        lines = np.zeros((self.height, self.width, 3), np.uint8)
        self._draw_threads(lines, placed, age, turned(np.array([[0.0, 0.05, 0.0]]), yaw, pitch)[0])
        picture += lines

        # A wide glow, blurred at quarter size, and the grey brain at half size: both are
        # soft anyway, and small pictures are quick.
        small = cv2.resize(picture, (self.width // 4, self.height // 4), interpolation=cv2.INTER_AREA)
        soft = cv2.resize(cv2.GaussianBlur(small, (0, 0), 3.2) * 0.9, (self.width // 2, self.height // 2))
        soft += self._draw_tissue(yaw, pitch)
        picture += cv2.resize(soft, (self.width, self.height))
        picture += BACKGROUND
        # Rolls off towards white instead of cutting off, so bright spots keep their color.
        np.multiply(picture, -1 / 210.0, out=picture)
        cv2.exp(picture, picture)
        return ((1 - picture) * 255).astype(np.uint8)

    def _draw_tissue(self, yaw, pitch) -> np.ndarray:
        """The grey brain, at half size."""
        side = turned(self.tissue_normal, yaw, pitch)
        light = 1.5 * np.clip(side[:, 2] * 1.5, 0, 1) * (0.55 + 0.45 * np.clip(side[:, 1] + 0.5, 0, 1))
        light += 0.3 * np.exp(-((side[:, 2] / 0.2) ** 2))  # a lit outline
        column, row = self._on_screen(turned(self.tissue, yaw, pitch))
        dots = Dots(self.width // 2, self.height // 2)
        dots.add(column / 2, row / 2, light * self.tissue_light, np.ones(1), 0)
        gray = cv2.GaussianBlur(dots.picture(), (0, 0), 0.8)
        return gray[:, :, None] * TISSUE

    def _draw_threads(self, picture, placed, age, center) -> None:
        """Curves through the inside of the brain, with a spark running along each.
        A layer keeps its old ones until the wave gets there; without that they flicker."""
        along = np.linspace(0, 1, 14)[:, None]
        fade = np.exp(-max(0.0, age - WAVE_SECONDS) / 0.5)

        def reached(below):
            return age >= WAVE_SECONDS * self.names.index(below) / len(self.names)

        current = [hop for hop in self.threads if reached(hop[0])]
        current += [hop for hop in self.old_threads if not reached(hop[0])]
        for below, start, above, end in current:
            color = np.array(LAYERS[below][0]) * 0.42 * fade
            for a, b in zip(placed[below][start], placed[above][end]):
                bend = (a + b) / 2 * 0.45 + center * 0.55
                curve = (1 - along) ** 2 * a + 2 * along * (1 - along) * bend + along**2 * b
                column, row = self._on_screen(curve)
                line = np.stack([column, row], 1)
                cv2.polylines(picture, [np.rint(line * 8).astype(np.int32)], False, color.tolist(), 1, cv2.LINE_AA, 3)
                spark = line[int((age * 9 + 0.13 * a[0]) % 1 * 13)]
                cv2.circle(picture, tuple(int(v) for v in np.rint(spark)), 2, (color * 2.2).tolist(), -1, cv2.LINE_AA)

    def middle_of(self, name: str, yaw: float, pitch: float) -> tuple[float, float]:
        """Where a layer's label should point: the near side's middle, in pixels."""
        spots = turned(self.spots[name], yaw, pitch)
        near = spots[spots[:, 2] >= np.median(spots[:, 2])]
        column, row = self._on_screen(near)
        return float(np.median(column)), float(np.median(row))


_rng = np.random.default_rng(3)
VALUE_BALL = _rng.normal(size=(500, 3))
VALUE_BALL *= 0.075 / np.linalg.norm(VALUE_BALL, axis=1, keepdims=True) * _rng.uniform(0.2, 1, (500, 1))


def frames_seen(screen: np.ndarray, extra: bool) -> list[np.ndarray]:
    """The agent's input as color pictures, oldest first. With the extra inputs
    every second channel marks objects: danger in red, useful things in green."""
    channels = np.moveaxis(screen, -1, 0)
    if not extra:
        return [np.dstack([gray] * 3) for gray in channels]
    pictures = []
    for gray, marks in zip(channels[::2], channels[1::2]):
        picture = np.dstack([gray] * 3).astype(np.float32)
        picture[marks == 255] = picture[marks == 255] * 0.5 + np.array([127, 20, 20])
        picture[marks == 128] = picture[marks == 128] * 0.5 + np.array([20, 110, 40])
        pictures.append(picture.astype(np.uint8))
    return pictures


class Window:
    def __init__(self, title: str, buttons: list[str], shapes: dict, size: tuple[int, int]):
        self.title, self.buttons = title, buttons
        self.width, self.height = size
        pygame.display.init()  # not pygame.init(), which would also open the sound device
        pygame.font.init()
        pygame.display.set_caption(f"The agent's brain: {title}")
        self.screen = pygame.display.set_mode(size)
        self.small = pygame.font.SysFont("segoeui,dejavusans,arial", 14)
        self.big = pygame.font.SysFont("segoeui,dejavusans,arial", 20, bold=True)
        self.brain = Brain(shapes, len(buttons), (self.width, self.height - PANEL))
        self.neurons = {name: int(np.prod(shape)) for name, shape in shapes.items()}
        self.extra = shapes.get("senses", (0,))[0] < 1000 and "senses" in shapes
        self.sound = "senses" in shapes and not self.extra
        self.step = None
        self.chances = np.zeros(len(buttons))
        self.yaw, self.pitch, self.drag = 0.0, 0.0, False

    def receive(self, step: dict, now: float) -> None:
        scores = step["values"]["buttons"]
        self.chances = np.exp(scores - scores.max())
        self.chances /= self.chances.sum()
        self.step = step
        self.brain.receive(step, self.chances, now)

    def handle_events(self) -> bool:
        """False once the window is closed."""
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                return False
            if event.type in (pygame.MOUSEBUTTONDOWN, pygame.MOUSEBUTTONUP):
                self.drag = event.type == pygame.MOUSEBUTTONDOWN
            if event.type == pygame.MOUSEMOTION and self.drag:
                self.yaw -= event.rel[0] * 0.008
                self.pitch = float(np.clip(self.pitch + event.rel[1] * 0.006, -1.2, 1.2))
        return True

    def draw(self, now: float) -> None:
        yaw = self.yaw + 0.32 * np.sin(now * 0.35)  # turns a little by itself, to look solid
        pitch = self.pitch + 0.14 + 0.04 * np.sin(now * 0.23)
        picture = self.brain.draw(now, yaw, pitch)
        self.screen.fill(BACKGROUND.astype(int).tolist())
        self.screen.blit(pygame.image.frombuffer(picture.tobytes(), picture.shape[1::-1], "RGB"), (0, 0))
        self._write(self.big, self.title, WHITE, (16, 10))
        self._write(self.small, "Each colored dot is a neuron, as bright as its output. "
                    "Threads: what led to the button.", QUIET, (16, 36))
        self._draw_labels(yaw, pitch)
        if self.step is not None:
            self._draw_eyes(yaw, pitch, now)
            self._draw_buttons(yaw, pitch, now)
        pygame.display.flip()

    def _write(self, font, text, color, corner, right=False) -> pygame.Rect:
        # On a dark patch, to stay readable in front of the brain.
        image = font.render(text, True, color, BACKGROUND.astype(int).tolist())
        rect = image.get_rect(topright=corner) if right else image.get_rect(topleft=corner)
        return self.screen.blit(image, rect)

    def _draw_labels(self, yaw, pitch) -> None:
        """Names along both edges, each with a line to its layer. Sorted by
        height, so the lines don't cross."""
        found = []
        for name in self.brain.names:
            text = LAYERS[name][2]
            if name == "senses" and self.sound:
                text = "Sound"
            count = f"{self.neurons[name]:,}"
            found.append((*self.brain.middle_of(name, yaw, pitch), text, count, LAYERS[name][0]))
        if self.brain.value_range is not None:
            spot = self.brain._on_screen(turned(brain_shape.VALUE_SPOT[None], yaw, pitch))
            found.append((float(spot[0][0]), float(spot[1][0]), "Expected reward", "1", VALUE_COLOR))
        found.sort()
        left = sorted(found[:len(found) // 2], key=lambda label: label[1])
        right = sorted(found[len(found) // 2:], key=lambda label: label[1])
        room = self.brain.height - 110
        for labels, on_right in ((left, False), (right, True)):
            for i, (x, y, text, count, color) in enumerate(labels):
                top = 76 + int(room * (i + 0.15) / len(labels))
                edge = self.width - 16 if on_right else 16
                name = self._write(self.small, text, color, (edge, top), on_right)
                self._write(self.small, count, QUIET, (edge, top + 17), on_right)
                start = (name.left - 6 if on_right else name.right + 6, name.centery)
                pygame.draw.aaline(self.screen, [c // 2 for c in color], start, (x, y))
                pygame.draw.circle(self.screen, color, (x, y), 3, 1)

    def _cable(self, points, color, now) -> None:
        """A nerve: a smooth line through three points, with a spark after each step."""
        a, b, c = (np.array(point, float) for point in points)
        t = np.linspace(0, 1, 24)[:, None]
        line = (1 - t) ** 2 * a + 2 * t * (1 - t) * b + t**2 * c
        pygame.draw.aalines(self.screen, [v // 3 for v in color], False, line)
        age = (now - self.brain.arrived) / WAVE_SECONDS
        if age < 1:
            pygame.draw.circle(self.screen, color, line[int(age * 23)], 4)

    def _draw_eyes(self, yaw, pitch, now) -> None:
        """The frames the agent got, the newest nearest to the brain, with the spots
        the threads end at."""
        frames = frames_seen(self.step["screen"], self.extra)
        size = min(116, (self.width - 300) // len(frames) - 6)
        top = self.height - size - 16
        self._write(self.small, f"What it sees: its last {len(frames)} frames" if len(frames) > 1
                    else "What it sees", QUIET, (16, top - 22))
        for i, frame in enumerate(frames):
            image = pygame.image.frombuffer(frame.tobytes(), frame.shape[1::-1], "RGB")
            corner = (16 + i * (size + 6), top)
            self.screen.blit(pygame.transform.scale(image, (size, size)), corner)
        # A layer 1 neuron looks at 8x8 pixels, 4 apart (envs/agent_view.py makes 84x84).
        blue = LAYERS["conv1"][0]
        for below, start, _, _ in self.step["threads"]:
            if below == "conv1":
                _, rows, columns = np.unravel_index(start, self.step["values"]["conv1"].shape)
                for row, column in zip(rows, columns):
                    box = np.array([column * 4, row * 4, 8, 8]) * size / 84
                    pygame.draw.rect(self.screen, blue, (corner[0] + box[0], top + box[1], box[2], box[3]), 1)
        pygame.draw.rect(self.screen, blue, (*corner, size, size), 1)
        x, y = self.brain.middle_of("conv1", yaw, pitch)
        self._cable([(corner[0] + size // 2, top), (self.width * 0.33, self.brain.height * 0.72), (x, y)], blue, now)

    def _draw_buttons(self, yaw, pitch, now) -> None:
        """How likely each button is, and the one that was pressed."""
        red = LAYERS["buttons"][0]
        row = min(22, (PANEL - 40) // len(self.buttons))
        top = self.height - 16 - row * len(self.buttons)
        left = self.width - 250
        self._write(self.small, "Which button to press", QUIET, (left, top - 22))
        for i, (name, chance) in enumerate(zip(self.buttons, self.chances)):
            pressed = i == self.step["action"]
            y = top + i * row
            pygame.draw.rect(self.screen, (34, 36, 50), (left + 130, y + 4, 104, row - 8))
            pygame.draw.rect(self.screen, red if pressed else (120, 70, 80),
                             (left + 130, y + 4, int(104 * chance), row - 8))
            if row >= 14:
                self._write(self.small, name.replace("_", " ").lower(), WHITE if pressed else QUIET, (left, y + row // 2 - 9))
            if pressed:
                stem = turned(np.array([[-0.36, -0.92, 0.0]]), yaw, pitch)
                x, bottom = self.brain._on_screen(stem)
                self._cable([(x[0], bottom[0]), (left - 24, self.brain.height), (left - 8, y + row // 2)], red, now)


def run_window(pipe, title, buttons, shapes, position, size) -> None:
    """The whole life of the window process. pipe: we ask for a step by sending
    anything, and get one back when the agent makes its next choice."""
    if sys.platform == "win32":
        ctypes.windll.user32.SetProcessDPIAware()  # real pixels, like envs/hd_view.py
    os.environ["SDL_VIDEO_WINDOW_POS"] = f"{position[0]},{position[1]}"
    cv2.setNumThreads(2)  # leave the processor to the game
    window = Window(title, buttons, shapes, size)
    clock = pygame.time.Clock()
    try:
        pipe.send("ready")
        while window.handle_events():
            if pipe.poll():
                window.receive(pipe.recv(), time.perf_counter())
                pipe.send("ready")
            window.draw(time.perf_counter())
            clock.tick(FPS)
    except (EOFError, OSError):
        pass  # the watching process ended
    pipe.close()
    pygame.quit()
