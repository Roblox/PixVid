# Copyright 2026 Roblox Corporation
# SPDX-License-Identifier: Apache-2.0

import math
import threading

import numpy as np

MODES = ("manual", "walk", "wander", "pan", "preset")
_UP = np.array([0.0, -1.0, 0.0])
_MAX_PITCH = math.radians(60.0)


def _rotation_y(angle: float) -> np.ndarray:
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])


def _rotation_x(angle: float) -> np.ndarray:
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])


def relative_path(c2w: list) -> list[np.ndarray]:
    c2w = np.asarray(c2w, dtype=np.float64)
    inv = np.linalg.inv(c2w[0])
    return [inv @ m for m in c2w]


class camera_rig:
    def __init__(self, mode: str, speed: float, turn: float, path: list[np.ndarray] | None = None, seed: int = 0):
        assert mode in MODES, f"Unknown camera mode {mode!r}."
        self.mode = mode
        self.speed = speed
        self.turn = turn
        self.path = path
        self.move = np.zeros(3)
        self.look = np.zeros(2)
        self.c2w = np.eye(4)
        self.frame = 0
        self._delta = np.eye(4)
        self._yaw_rate = 0.0
        self._rng = np.random.default_rng(seed)
        self._lock = threading.Lock()

    def set(self, **kwargs) -> None:
        with self._lock:
            for key, value in kwargs.items():
                if key in ("move", "look"):
                    value = np.clip(np.asarray(value, dtype=np.float64), -1.0, 1.0)
                setattr(self, key, value)

    def advance(self) -> np.ndarray:
        with self._lock:
            pose = self.c2w.copy()
            self._step()
            self.frame += 1
            return pose

    def _autopilot(self) -> tuple[float, float]:
        t = self.frame
        if self.mode == "walk":
            return 1.0, 0.35 * math.sin(2 * math.pi * t / 160)
        if self.mode == "wander":
            self._yaw_rate = float(np.clip(0.97 * self._yaw_rate + 0.12 * self._rng.normal(), -1.2, 1.2))
            return 1.0, self._yaw_rate
        if self.mode == "pan":
            return 0.0, 0.8
        return 0.0, 0.0

    def _step(self) -> None:
        if self.mode == "preset" and self.path is not None:
            if self.frame + 1 < len(self.path):
                self._delta = np.linalg.inv(self.path[self.frame]) @ self.path[self.frame + 1]
            self.c2w = self.c2w @ self._delta
            forward, yaw = 0.0, 0.0
        else:
            forward, yaw = self._autopilot()
        strafe, up, push = self.move
        yaw = math.radians(yaw * self.turn + 1.5 * self.turn * self.look[0])
        pitch = math.radians(1.0 * self.turn * self.look[1])

        rotation = self.c2w[:3, :3]
        rotation = _rotation_y(yaw) @ rotation
        elevation = math.asin(float(np.clip(-rotation[1, 2], -1.0, 1.0)))
        pitch = float(np.clip(elevation + pitch, -_MAX_PITCH, _MAX_PITCH)) - elevation
        rotation = rotation @ _rotation_x(pitch)

        heading = np.array([rotation[0, 2], 0.0, rotation[2, 2]])
        heading /= max(np.linalg.norm(heading), 1e-8)
        right = np.array([heading[2], 0.0, -heading[0]])
        step = (forward + push) * heading + strafe * right + up * _UP
        self.c2w[:3, :3] = rotation
        self.c2w[:3, 3] += self.speed * step
