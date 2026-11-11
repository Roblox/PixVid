# Copyright 2026 Roblox Corporation
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import asyncio
import base64
import dataclasses
import io
import json
import math
import os
import struct
import threading
import time
import traceback

import fastapi
import fastapi.responses
import fastapi.staticfiles
import numpy as np
import PIL.Image
import torch
import torchvision

import pixvid

from .camera import MODES, camera_rig, relative_path

_STATIC_DIR = os.path.join(os.path.dirname(__file__), "static")
_HEIGHT, _WIDTH = 480, 864
_HEADER = struct.Struct("<I")


@dataclasses.dataclass
class model_entry:
    name: str
    label: str
    pipeline: object
    session: type | None
    options: dict
    max_ahead: int


class _cancelled(Exception):
    pass


def _kernels_setting(request: dict) -> bool | None:
    """The demo's Kernels toggle: on or off as the user chose, or automatic when the request does not say."""
    value = request.get("kernels")
    return None if value is None else bool(value)


def load_presets(directory: str) -> dict[str, dict]:
    with open(os.path.join(directory, "presets.json")) as f:
        return {p["name"]: p for p in json.load(f)}


def _fit(image: PIL.Image.Image) -> torch.Tensor:
    image = image.convert("RGB")
    scale = max(_WIDTH / image.width, _HEIGHT / image.height)
    size = math.ceil(image.width * scale), math.ceil(image.height * scale)
    image = image.resize(size, PIL.Image.Resampling.LANCZOS)
    left, top = (size[0] - _WIDTH) // 2, (size[1] - _HEIGHT) // 2
    image = image.crop((left, top, left + _WIDTH, top + _HEIGHT))
    return torch.from_numpy(np.asarray(image).copy()).permute(2, 0, 1).unsqueeze(0)


def _decode_upload(data_url: str) -> torch.Tensor:
    payload = data_url.split(",", 1)[-1]
    return _fit(PIL.Image.open(io.BytesIO(base64.b64decode(payload))))


def _encode(frames: torch.Tensor) -> list[bytes]:
    encoded = torchvision.io.encode_jpeg(list(frames), quality=90)
    return [t.cpu().numpy().tobytes() for t in encoded]


def _pose_summary(pose: np.ndarray) -> list[float]:
    forward = pose[:3, 2]
    return [float(pose[0, 3]), float(pose[2, 3]), float(math.atan2(forward[0], forward[2]))]


class generation:
    def __init__(self, entry: model_entry, request: dict, image: torch.Tensor, path, send, gpu: threading.Lock):
        self.entry = entry
        self.request = request
        self.image = image
        self.send = send
        self.gpu = gpu
        camera = request.get("camera", {})
        self.rig = camera_rig(
            camera.get("mode", "walk"),
            float(camera.get("speed", 0.02)),
            float(camera.get("turn", 1.0)),
            path,
            int(request.get("seed", 0)),
        )
        self.played = -1
        self.stopped = threading.Event()
        self.ready = threading.Condition()
        self.thread = threading.Thread(target=self._run, daemon=True)

    def start(self) -> None:
        self.thread.start()

    def stop(self) -> None:
        self.stopped.set()
        with self.ready:
            self.ready.notify_all()

    def ack(self, frame: int) -> None:
        with self.ready:
            self.played = max(self.played, frame)
            self.ready.notify_all()

    def _wait(self, produced: int) -> bool:
        with self.ready:
            while not self.stopped.is_set() and produced - self.played > self.entry.max_ahead:
                self.ready.wait(0.25)
        return not self.stopped.is_set()

    def _run(self) -> None:
        if not self.gpu.acquire(blocking=False):
            self.send({"type": "busy"})
            return
        try:
            if self.entry.session is None:
                self._generate_clip()
            else:
                self._generate()
        except _cancelled:
            pass
        except Exception as e:
            traceback.print_exc()
            self.send({"type": "error", "message": f"{type(e).__name__}: {e}"})
        finally:
            torch.cuda.empty_cache()
            self.gpu.release()
            self.send({"type": "stopped"})

    def _generate(self) -> None:
        entry, request = self.entry, self.request
        options = {k: request[k] for k in entry.options if k in request}
        with pixvid.use_kernels(_kernels_setting(request)):
            session = entry.session(
                entry.pipeline, self.image, request["prompt"], int(request.get("seed", 0)), **options
            )
            limit = entry.session.max_frames
            self.send({"type": "started", "model": entry.name, "max_frames": limit})
            poses, produced = [], 0
            while self._wait(produced):
                count = session.frames_per_step
                if limit is not None and produced + count > limit:
                    self.send({"type": "end", "message": f"Reached {limit} frames."})
                    return
                poses += [self.rig.advance() for _ in range(count)]
                c2w = torch.from_numpy(np.stack([poses[i] for i in session.pose_indices()])).float()
                start = time.perf_counter()
                frames = session.step(c2w)
                jpegs = _encode(frames)
                ms = (time.perf_counter() - start) * 1e3
                path = [_pose_summary(p) for p in poses[produced : produced + count]]
                self.send({"type": "step", "first": produced, "count": count, "ms": ms, "path": path})
                for i, jpeg in enumerate(jpegs):
                    self.send(_HEADER.pack(produced + i) + jpeg)
                produced += count
        del session

    def _generate_clip(self) -> None:
        entry, request = self.entry, self.request
        options = {k: type(v)(request[k]) for k, v in entry.options.items() if k in request}
        config = entry.pipeline.model.config
        steps = options.get("num_steps", entry.options["num_steps"])
        self.send({"type": "started", "model": entry.name, "max_frames": config.num_frames, "steps": steps})
        start = time.perf_counter()

        def progress(step: int) -> None:
            torch.cuda.synchronize()
            if self.stopped.is_set():
                raise _cancelled
            ms = (time.perf_counter() - start) * 1e3
            self.send({"type": "progress", "step": step + 1, "steps": steps, "ms": ms})

        with pixvid.use_kernels(_kernels_setting(request)):
            frames = entry.pipeline([request["prompt"]], int(request.get("seed", 0)), callback=progress, **options)[0]
        ms = (time.perf_counter() - start) * 1e3
        jpegs = _encode(frames)
        self.send({"type": "clip", "count": len(jpegs), "ms": ms, "resolution": [config.height, config.width]})
        for i, jpeg in enumerate(jpegs):
            self.send(_HEADER.pack(i) + jpeg)


def create_app(
    models: dict[str, model_entry], presets_dir: str, t2v_presets_dir: str, warmup: bool = True
) -> fastapi.FastAPI:
    presets = load_presets(presets_dir)
    t2v_presets = load_presets(t2v_presets_dir)
    gpu = threading.Lock()
    state = {"ready": not warmup}

    def warm() -> None:
        with gpu:
            image = _fit(PIL.Image.open(os.path.join(presets_dir, next(iter(presets.values()))["image"])))
            for entry in models.values():
                print(f"[warmup] {entry.name}", flush=True)
                if entry.session is None:
                    with pixvid.use_kernels(None):
                        entry.pipeline(["warmup"], num_steps=1, guidance_scale=1.0)
                    torch.cuda.empty_cache()
                    continue
                with pixvid.use_kernels(None):
                    session = entry.session(entry.pipeline, image, "warmup", 0)
                    rig = camera_rig("walk", 0.02, 1.0)
                    poses = []
                    while len(poses) < 120:
                        poses += [rig.advance() for _ in range(session.frames_per_step)]
                        _encode(
                            session.step(torch.from_numpy(np.stack([poses[i] for i in session.pose_indices()])).float())
                        )
                    del session
                torch.cuda.empty_cache()
            state["ready"] = True
            print("[warmup] done", flush=True)

    if warmup:
        threading.Thread(target=warm, daemon=True).start()

    # No /docs, /redoc or /openapi.json: the generated docs pages load scripts from a CDN.
    app = fastapi.FastAPI(title="pixvid", docs_url=None, redoc_url=None, openapi_url=None)
    app.mount("/presets", fastapi.staticfiles.StaticFiles(directory=presets_dir), name="presets")
    app.mount("/static", fastapi.staticfiles.StaticFiles(directory=_STATIC_DIR), name="static")

    @app.get("/")
    async def index() -> fastapi.responses.FileResponse:
        return fastapi.responses.FileResponse(os.path.join(_STATIC_DIR, "index.html"))

    @app.get("/api/config")
    async def config() -> dict:
        return {
            "ready": state["ready"],
            "busy": gpu.locked(),
            "gpu": torch.cuda.get_device_name(),
            "kernels": {"available": pixvid.kernels_available(), "enabled": pixvid.kernels_enabled()},
            "resolution": [_HEIGHT, _WIDTH],
            "camera_modes": MODES,
            "models": [
                {
                    "name": e.name,
                    "label": e.label,
                    "options": e.options,
                    "kind": "world" if e.session is not None else "t2v",
                    "max_frames": e.session.max_frames if e.session is not None else e.pipeline.model.config.num_frames,
                }
                for e in models.values()
            ],
            "presets": [
                {
                    "name": p["name"],
                    "title": p.get("title", p["name"]),
                    "prompt": p["prompt"],
                    "image": f"/presets/{p['image']}",
                    "camera": p.get("camera", {"mode": "walk", "speed": 0.05, "turn": 1.0}),
                }
                for p in presets.values()
            ],
            "t2v_presets": list(t2v_presets.values()),
        }

    @app.websocket("/ws")
    async def stream(socket: fastapi.WebSocket) -> None:
        await socket.accept()
        loop = asyncio.get_running_loop()
        outbox: asyncio.Queue = asyncio.Queue()
        worker: generation | None = None

        def send(message) -> None:
            loop.call_soon_threadsafe(outbox.put_nowait, message)

        async def pump() -> None:
            while True:
                message = await outbox.get()
                if isinstance(message, bytes):
                    await socket.send_bytes(message)
                else:
                    await socket.send_text(json.dumps(message))

        sender = asyncio.create_task(pump())
        try:
            while True:
                data = json.loads(await socket.receive_text())
                kind = data.get("type")
                if kind == "start":
                    if worker is not None:
                        worker.stop()
                        await asyncio.to_thread(worker.thread.join)
                    entry = models.get(data.get("model"))
                    if entry is None or not data.get("prompt"):
                        send({"type": "error", "message": "Pick a model and a prompt."})
                        continue
                    if not state["ready"]:
                        send({"type": "error", "message": "Warming up."})
                        continue
                    if entry.session is None:
                        worker = generation(entry, data, None, None, send, gpu)
                        worker.start()
                        continue
                    preset = presets.get(data.get("preset"))
                    if data.get("image"):
                        image = _decode_upload(data["image"])
                    elif preset is not None:
                        image = _fit(PIL.Image.open(os.path.join(presets_dir, preset["image"])))
                    else:
                        send({"type": "error", "message": "Pick a scene or upload an image."})
                        continue
                    path = relative_path(preset["c2w"]) if preset is not None and not data.get("image") else None
                    worker = generation(entry, data, image, path, send, gpu)
                    worker.start()
                elif worker is None:
                    continue
                elif kind == "stop":
                    worker.stop()
                elif kind == "played":
                    worker.ack(int(data["frame"]))
                elif kind == "control":
                    worker.rig.set(move=data.get("move", [0, 0, 0]), look=data.get("look", [0, 0]))
                elif kind == "camera":
                    updates = {k: float(data[k]) for k in ("speed", "turn") if k in data}
                    if data.get("mode") in MODES:
                        updates["mode"] = data["mode"]
                    worker.rig.set(**updates)
        except fastapi.WebSocketDisconnect:
            pass
        finally:
            if worker is not None:
                worker.stop()
            sender.cancel()

    return app
