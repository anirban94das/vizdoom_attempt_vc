"""The window of watch.py --network: draws the agent's network, layer by layer.

Runs in a process of its own (started by network_view.py), so no PyTorch here.
The signal runs from left to right: the frames, three picture layers, the summary,
the layers after it, the buttons. Every step brings what each layer put out; the
window lights the layers one after the other and lets the lines fade until the next step.

- A big circle in layers 1 to 3 is one filter. Inside it is a small picture of its
  neurons: bright where the filter found what it looks for.
- A dot in the other layers is one neuron, as bright as its output, compared with the
  strongest in its layer lately. A button is as bright as its probability.
- Thin lines are the strongest connections into each circle, brighter while the circle
  they come from is active. Drawing all of them would only give a grey area.
- Bright lines are the neurons that pushed hardest for the chosen button.
"""

import ctypes
import os
import sys
import time

import cv2
import numpy as np
import pygame

BACKGROUND = (7, 8, 16)
WHITE = (232, 236, 246)
QUIET = (140, 148, 170)
# In signal order: color, circles side by side, name in the window.
LAYERS = {
    "conv1": ((70, 140, 255), 1, "Layer 1"),
    "conv2": ((40, 205, 225), 2, "Layer 2"),
    "conv3": ((70, 225, 130), 2, "Layer 3"),
    "summary": ((255, 200, 70), 6, "Summary"),
    "senses": ((255, 120, 190), 4, "Status"),  # or "Sound"; below the summary
    "memory": ((190, 130, 255), 4, "Memory"),
    "thought1": ((255, 165, 60), 1, "Thinking 1"),
    "thought2": ((255, 130, 60), 1, "Thinking 2"),
    "buttons": ((255, 85, 85), 1, "Buttons"),
}
SENSE_DOTS = 128  # a step of sound has thousands of samples; draw the loudest per stretch

WAVE_SECONDS = 0.07  # from the frames to the buttons; a step takes 0.11
GLIDE_SECONDS = 0.035  # how quickly a circle moves to its new brightness
TOP, BOTTOM = 116, 20  # room for the title and the layer names
FPS = 30


class Network:
    """The circles and lines, without text and frames."""

    def __init__(self, shapes: dict[str, tuple[int, ...]], buttons: int, wires: list[tuple], size: tuple[int, int], name_room: int):
        """name_room: pixels on the right for the names of the buttons."""
        self.width, self.height = size
        self.shapes, self.buttons = shapes, buttons
        self.names = [name for name in LAYERS if name in shapes]
        self.frame_size = int(min(120, self.width * 0.13))
        self._place(name_room)
        self.shown = {name: np.zeros(self._drawn_shape(name), np.float32) for name in self.names}
        self.goal = {name: np.zeros_like(shown) for name, shown in self.shown.items()}
        self.peak = dict.fromkeys(self.names, 1e-6)
        self.wires = [
            (below, self.circle_of(below, start), above, self.circle_of(above, end))
            for below, start, above, end in wires
        ]
        self.wires_shown = np.zeros((self.height, self.width, 3), np.float32)
        self.wires_goal = self._draw_wires()
        self.paths: list[tuple] = []
        self.old_paths: list[tuple] = []
        self.arrived = -10.0
        self.last_draw = 0.0

    def _drawn_shape(self, name: str) -> tuple[int, ...]:
        """One number per circle, or a small picture per circle in a picture layer."""
        if name == "senses":
            return (min(SENSE_DOTS, self.shapes[name][0]),)
        return self.shapes[name]

    def circle_of(self, name: str, neurons: np.ndarray) -> np.ndarray:
        """Which circle each neuron is drawn in."""
        return neurons * self._drawn_shape(name)[0] // int(np.prod(self.shapes[name]))

    def _place(self, name_room: int) -> None:
        """Sets each layer's circles (x, y), their radius and the layer's middle x."""
        self.circles, self.radius, self.middle, self.top = {}, {}, {}, {}
        columns = [name for name in self.names if name != "senses"]
        left, right = 16 + self.frame_size, self.width - name_room
        room = self.height - TOP - BOTTOM
        for i, name in enumerate(columns, 1):
            self.middle[name] = left + (right - left) * i / len(columns)
        for name in self.names:
            top, bottom = TOP, TOP + room
            if "senses" in self.names and name in ("summary", "senses"):
                border = TOP + room * 0.72
                top, bottom = (TOP, border) if name == "summary" else (border + 54, bottom)
            self.middle["senses"] = self.middle["summary"] if "summary" in self.middle else left
            count, side_by_side = self._drawn_shape(name)[0], LAYERS[name][1]
            if name == "senses" and count == SENSE_DOTS:
                side_by_side = 8
            rows = -(-count // side_by_side)
            gap = min((bottom - top) / (rows + 0.5), 64)
            self.radius[name] = int(np.clip(gap * 0.44, 2, 16))
            column, row = np.divmod(np.arange(count), rows)
            x = self.middle[name] + (column - (side_by_side - 1) / 2) * max(gap, 2 * self.radius[name] + 1)
            y = (top + bottom) / 2 + (row - (rows - 1) / 2 + (0.25 if side_by_side == 2 else 0) * (2 * column - 1)) * gap
            self.circles[name] = np.stack([x, y], 1)
            self.top[name] = top

    def receive(self, step: dict, probabilities: np.ndarray, now: float) -> None:
        for name in self.names:
            if name == "buttons":
                self.goal[name] = probabilities.astype(np.float32)
                continue
            strength = np.abs(step["values"][name]).astype(np.float32)
            if name == "senses" and len(strength) > SENSE_DOTS:
                strength = np.array([part.max() for part in np.array_split(strength, SENSE_DOTS)])
            # The strongest lately; falls slowly, so a quiet moment looks quiet.
            self.peak[name] = max(np.percentile(strength, 99.7), 0.99 * self.peak[name], 1e-6)
            self.goal[name] = np.minimum(strength / self.peak[name], 1.0)
        self.old_paths = self.paths
        self.paths = [
            (below, self.circle_of(below, start), above, self.circle_of(above, end))
            for below, start, above, end in step["threads"]
        ]
        self.wires_goal = self._draw_wires()
        self.arrived = now

    def _lines(self, picture, starts, ends, light, color) -> None:
        for start, end, bright in zip(np.rint(starts * 8).astype(int), np.rint(ends * 8).astype(int), light):
            cv2.line(picture, start.tolist(), end.tolist(), [c * float(bright) for c in color], 1, cv2.LINE_AA, 3)

    def _draw_wires(self) -> np.ndarray:
        """The thin lines, as bright as where they start. Once per step: there are many."""
        picture = np.zeros((self.height, self.width, 3), np.uint8)
        for below, start, above, end in self.wires:
            goal = self.goal[below]
            active = goal.reshape(len(goal), -1).max(1)[start]
            order = np.argsort(active)  # the bright ones on top
            self._lines(picture, self.circles[below][start][order], self.circles[above][end][order],
                        0.10 + 0.28 * active[order] ** 2, LAYERS[below][0])
        return picture.astype(np.float32)

    def draw(self, now: float) -> np.ndarray:
        """(height, width, 3) colors, uint8."""
        age, passed = now - self.arrived, min(now - self.last_draw, 0.2)
        self.last_draw = now
        glide = 1 - np.exp(-passed / GLIDE_SECONDS)
        cv2.accumulateWeighted(self.wires_goal, self.wires_shown, glide)
        picture = cv2.convertScaleAbs(self.wires_shown)
        for name in self.names:
            if self._reached(name, age):
                self.shown[name] += (self.goal[name] - self.shown[name]) * glide
            self._draw_circles(picture, name)
        self._draw_paths(picture, age)
        # A soft glow, blurred at quarter size, which is quick and looks the same.
        small = cv2.resize(picture, (self.width // 4, self.height // 4), interpolation=cv2.INTER_AREA)
        glow = cv2.resize(cv2.GaussianBlur(small, (0, 0), 2.5), (self.width, self.height))
        picture = cv2.addWeighted(picture, 1, glow, 0.6, 0)
        return cv2.add(picture, (*BACKGROUND, 0))

    def _reached(self, name: str, age: float) -> bool:
        return age >= WAVE_SECONDS * self.names.index(name) / len(self.names)

    def _draw_circles(self, picture, name: str) -> None:
        color, radius, shown = np.array(LAYERS[name][0]), self.radius[name], self.shown[name]
        spots = np.rint(self.circles[name]).astype(int)
        if shown.ndim == 1:
            for spot, light in zip(spots.tolist(), shown):
                cv2.circle(picture, spot, radius, (color * (0.13 + 0.87 * float(light))).tolist(), -1, cv2.LINE_AA)
            return
        # The filter's own picture, cut to a circle.
        across = 2 * radius + 1
        y, x = np.mgrid[-radius:radius + 1, -radius:radius + 1]
        inside = x**2 + y**2 <= radius**2
        rows, columns = np.arange(across) * shown.shape[1] // across, np.arange(across) * shown.shape[2] // across
        maps = (0.10 + 0.90 * shown[:, rows][:, :, columns])[..., None] * color
        for spot, small in zip(spots.tolist(), maps.astype(np.uint8)):
            corner = picture[spot[1] - radius:spot[1] + radius + 1, spot[0] - radius:spot[0] + radius + 1]
            corner[inside] = small[inside]
            cv2.circle(picture, spot, radius, (color * 0.55).tolist(), 1, cv2.LINE_AA)

    def _draw_paths(self, picture, age: float) -> None:
        """The bright lines, with a spark running along each. A layer keeps its old
        ones until the signal gets there; without that they flicker."""
        fade = 0.45 + 0.55 * np.exp(-max(0.0, age - WAVE_SECONDS) / 0.5)
        current = [hop for hop in self.paths if self._reached(hop[0], age)]
        current += [hop for hop in self.old_paths if not self._reached(hop[0], age)]
        for below, start, above, end in current:
            color = np.minimum(np.array(LAYERS[below][0]) * 0.6 + 100, 255) * fade
            # From edge to edge, so that they don't cover the circles.
            starts = self.circles[below][start] + [self.radius[below], 0]
            ends = self.circles[above][end] - [self.radius[above], 0]
            self._lines(picture, starts, ends, np.ones(len(starts)), color)
            for spark in np.rint(starts + (ends - starts) * (age * 9 % 1)).astype(int):
                cv2.circle(picture, spark.tolist(), 2, color.tolist(), -1, cv2.LINE_AA)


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
    def __init__(self, title: str, buttons: list[str], shapes: dict, wires: list[tuple], size: tuple[int, int]):
        self.title, self.buttons = title, buttons
        self.width, self.height = size
        pygame.display.init()  # not pygame.init(), which would also open the sound device
        pygame.font.init()
        pygame.display.set_caption(f"The agent's network: {title}")
        self.screen = pygame.display.set_mode(size)
        self.small = pygame.font.SysFont("segoeui,dejavusans,arial", 12)
        self.big = pygame.font.SysFont("segoeui,dejavusans,arial", 20, bold=True)
        longest = max(self.small.size(self._button_text(name, 1))[0] for name in buttons)
        self.network = Network(shapes, len(buttons), wires, size, name_room=longest + 34)
        self.shapes = shapes
        self.sound = "senses" in shapes and shapes["senses"][0] > 1000
        self.step = None
        self.chances = np.zeros(len(buttons))

    def receive(self, step: dict, now: float) -> None:
        scores = step["values"]["buttons"]
        self.chances = np.exp(scores - scores.max())
        self.chances /= self.chances.sum()
        self.step = step
        self.network.receive(step, self.chances, now)

    def handle_events(self) -> bool:
        """False once the window is closed."""
        return all(event.type != pygame.QUIT for event in pygame.event.get())

    def draw(self, now: float) -> None:
        picture = self.network.draw(now)
        self.screen.blit(pygame.image.frombuffer(picture.tobytes(), picture.shape[1::-1], "RGB"), (0, 0))
        self._write(self.big, self.title, WHITE, (16, 8))
        self._write(self.small, "Brighter = more active. Bright lines: what led to the button it pressed.",
                    QUIET, (16, 36))
        self._draw_names()
        if self.step is not None:
            self._draw_frames()
            self._draw_buttons()
        pygame.display.flip()

    def _write(self, font, text, color, corner, centered=False) -> None:
        image = font.render(text, True, color)
        self.screen.blit(image, image.get_rect(midtop=corner) if centered else image.get_rect(topleft=corner))

    def _draw_names(self) -> None:
        """Above each layer: its name and how much of it there is."""
        for name in self.network.names:
            color, _, text = LAYERS[name]
            if name == "senses" and self.sound:
                text = "Sound"
            shape = self.shapes[name]
            x, y = self.network.middle[name], self.network.top[name]
            self._write(self.small, text, color, (x, y - 40), True)
            self._write(self.small, f"{shape[0]} filters" if len(shape) == 3 else f"{shape[0]:,}",
                        QUIET, (x, y - 25), True)

    def _draw_frames(self) -> None:
        """The frames the agent got, the newest at the bottom, with a line from each
        spot that mattered to the filter that looked at it."""
        frames = frames_seen(self.step["screen"], "senses" in self.shapes and not self.sound)
        size = self.network.frame_size
        x, y = 12, (self.height + TOP - BOTTOM - len(frames) * (size + 6)) // 2
        self._write(self.small, "What it sees", QUIET, (x, y - 20))
        for i, frame in enumerate(frames):
            image = pygame.image.frombuffer(frame.tobytes(), frame.shape[1::-1], "RGB")
            top = y + i * (size + 6)
            self.screen.blit(pygame.transform.scale(image, (size, size)), (x, top))
        blue = LAYERS["conv1"][0]
        circles, radius = self.network.circles["conv1"], self.network.radius["conv1"]
        for circle in circles:  # every filter looks at the whole picture
            pygame.draw.aaline(self.screen, (22, 38, 70), (x + size, top + size / 2), (circle[0] - radius, circle[1]))
        # A layer 1 neuron looks at 8x8 pixels, 4 apart (envs/agent_view.py makes 84x84).
        for below, start, _, _ in self.step["threads"]:
            if below == "conv1":
                filters, rows, columns = np.unravel_index(start, self.shapes["conv1"])
                for which, row, column in zip(filters, rows, columns):
                    box = pygame.Rect(x + column * 4 * size / 84, top + row * 4 * size / 84, 8 * size / 84, 8 * size / 84)
                    pygame.draw.rect(self.screen, blue, box, 1)
                    pygame.draw.aaline(self.screen, blue, box.center, (circles[which][0] - radius, circles[which][1]))
        pygame.draw.rect(self.screen, blue, (x, top, size, size), 1)

    @staticmethod
    def _button_text(name: str, chance: float) -> str:
        return f"{name.replace('_', ' ').lower()} {chance:.0%}"

    def _draw_buttons(self) -> None:
        """Beside each button's circle its name and how likely it is; a ring around the pressed one."""
        radius = self.network.radius["buttons"]
        for i, (name, chance) in enumerate(zip(self.buttons, self.chances)):
            x, y = np.rint(self.network.circles["buttons"][i]).astype(int).tolist()
            pressed = i == self.step["action"]
            if pressed:
                pygame.draw.circle(self.screen, WHITE, (x, y), radius + 3, 2)
            self._write(self.small, self._button_text(name, chance), WHITE if pressed else QUIET, (x + radius + 8, y - 8))


def run_window(pipe, window_class, title, buttons, shapes, wires, position, size) -> None:
    """The whole life of the window process. window_class: Window here or in brain_window.py. pipe: we ask for a step by sending
    anything, and get one back when the agent makes its next choice."""
    if sys.platform == "win32":
        ctypes.windll.user32.SetProcessDPIAware()  # real pixels, like envs/hd_view.py
    os.environ["SDL_VIDEO_WINDOW_POS"] = f"{position[0]},{position[1]}"
    cv2.setNumThreads(2)  # leave the processor to the game
    window = window_class(title, buttons, shapes, wires, size)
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
