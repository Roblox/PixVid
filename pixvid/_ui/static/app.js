const COLORS = { world: "#a78bfa", t2v_14b_960p: "#f472b6", t2v_14b_480p: "#fb923c", t2v_1p3b_480p: "#4ade80" };
const SPECS = {
  world: ["1 frame / step", "camera-controlled", "interactive", "unbounded"],
  t2v_14b_960p: ["21 frames", "960×1664", "Euler · CFG 4", "shift 22"],
  t2v_14b_480p: ["21 frames", "480×832", "Euler · CFG 4", "shift 11"],
  t2v_1p3b_480p: ["21 frames", "480×832", "Euler · CFG 4", "shift 15"],
};
const CLIP_FPS = 16;
const MODE_LABELS = { manual: "Manual", walk: "Walk", wander: "Wander", pan: "Look around", preset: "Preset path" };
const OPTION_LABELS = { noisy_kv: "Noisy KV cache", num_steps: "Denoising steps", guidance_scale: "CFG scale" };
const KEYS = {
  KeyA: ["move", 0, -1], KeyD: ["move", 0, 1], KeyE: ["move", 1, 1], KeyQ: ["move", 1, -1],
  KeyW: ["move", 2, 1], KeyS: ["move", 2, -1],
  ArrowLeft: ["look", 0, -1], ArrowRight: ["look", 0, 1], ArrowUp: ["look", 1, 1], ArrowDown: ["look", 1, -1],
};

const $ = (id) => document.getElementById(id);
const state = {
  config: null, model: null, kind: null, preset: null, t2vPreset: null, upload: null, mode: "walk", options: {},
  socket: null, running: false, queue: [], decoding: Promise.resolve(), genFps: 0, lastDraw: 0,
  frame: 0, path: [], distance: 0, pressed: new Set(), recorder: null, maxFrames: null, clip: null,
};
const isT2V = () => state.config.models.find((m) => m.name === state.model).kind === "t2v";
const canvas = $("canvas");
const ctx = canvas.getContext("2d");

function setMessage(text, error = false) {
  $("message").textContent = text || "";
  $("message").classList.toggle("error", error);
}

function setOverlay(text, loading = false) {
  $("overlay-text").textContent = text;
  $("overlay").classList.toggle("loading", loading);
}

function setLive(live) {
  $("viewport").classList.toggle("live", live);
}

function el(tag, props = {}, children = []) {
  const node = Object.assign(document.createElement(tag), props);
  for (const child of children) node.append(child);
  return node;
}

function renderModels() {
  const root = $("models");
  root.replaceChildren();
  for (const m of state.config.models) {
    const card = el("button", { className: "model" + (m.name === state.model ? " active" : "") }, [
      el("div", { className: "title" }, [el("i"), m.label]),
      el("div", { className: "specs" }, (SPECS[m.name] || []).map((s) => el("span", { textContent: s }))),
    ]);
    card.style.setProperty("--c", COLORS[m.name] || "#fff");
    card.onclick = () => selectModel(m.name);
    root.append(card);
  }
  const options = $("model-options");
  options.replaceChildren();
  const model = state.config.models.find((m) => m.name === state.model);
  for (const [key, value] of Object.entries(model.options)) {
    if (typeof value === "number") {
      const input = el("input", { type: "number", value, step: Number.isInteger(value) ? 1 : 0.5, min: 1 });
      input.onchange = () => (state.options[key] = Number(input.value));
      state.options[key] = value;
      options.append(el("label", { className: "option-number" }, [OPTION_LABELS[key] || key, input]));
      continue;
    }
    if (!(key in state.options)) state.options[key] = value;
    const input = el("input", { type: "checkbox", checked: state.options[key] });
    input.onchange = () => (state.options[key] = input.checked);
    options.append(el("label", { className: "toggle" }, [input, el("span"), OPTION_LABELS[key] || key]));
  }
  $("stat-horizon").textContent = model.max_frames ? model.max_frames : "∞";
}

function selectModel(name) {
  state.model = name;
  state.options = {};
  document.documentElement.style.setProperty("--accent", COLORS[name] || "#a78bfa");
  const t2v = isT2V();
  document.body.classList.toggle("t2v", t2v);
  $("start").textContent = t2v ? "Generate" : "Explore";
  $("stat-latency-label").textContent = t2v ? "Generation time" : "Step latency";
  $("gallery-title").textContent = t2v ? "Prompt" : "Scene";
  renderModels();
  const kind = t2v ? "t2v" : "world";
  if (kind !== state.kind) {
    state.kind = kind;
    selectPreset(t2v ? state.t2vPreset : state.preset);
  }
}

function renderGallery() {
  const root = $("gallery");
  root.replaceChildren();
  const t2v = isT2V();
  root.className = t2v ? "chips" : "gallery";
  if (t2v) {
    for (const p of state.config.t2v_presets) {
      const chip = el("button", { className: p.name === state.t2vPreset ? "active" : "", textContent: p.title });
      chip.onclick = () => selectPreset(p.name);
      root.append(chip);
    }
    return;
  }
  const active = state.upload ? null : state.preset;
  for (const p of state.config.presets) {
    const tile = el("button", { className: "scene" + (active === p.name ? " active" : "") }, [
      el("img", { src: p.image, alt: p.title, loading: "lazy" }),
      el("span", { textContent: p.title }),
    ]);
    tile.onclick = () => selectPreset(p.name);
    root.append(tile);
  }
  const file = el("input", { type: "file", accept: "image/*" });
  file.onchange = () => {
    const reader = new FileReader();
    reader.onload = () => {
      state.upload = reader.result;
      $("poster").src = reader.result;
      if (state.mode === "preset") selectMode("walk");
      renderGallery();
    };
    reader.readAsDataURL(file.files[0]);
  };
  const upload = el("label", { className: "scene upload world-only" + (state.upload ? " active" : ""), title: "Upload an image" }, [file, "+"]);
  root.append(upload);
}

function selectPreset(name) {
  if (isT2V()) {
    state.t2vPreset = name;
    $("prompt").value = state.config.t2v_presets.find((x) => x.name === name)?.prompt || "";
    return renderGallery();
  }
  const p = state.config.presets.find((x) => x.name === name);
  state.preset = name;
  state.upload = null;
  $("prompt").value = p.prompt;
  $("poster").src = p.image;
  $("speed").value = p.camera.speed;
  $("turn").value = p.camera.turn;
  selectMode(p.camera.mode);
  updateSliders();
  renderGallery();
}

function renderModes() {
  const root = $("modes");
  root.replaceChildren();
  for (const mode of state.config.camera_modes) {
    const chip = el("button", { className: mode === state.mode ? "active" : "", textContent: MODE_LABELS[mode] || mode });
    chip.onclick = () => selectMode(mode);
    root.append(chip);
  }
}

function selectMode(mode) {
  if (mode === "preset" && state.upload) return setMessage("Preset paths need a preset scene.", true);
  state.mode = mode;
  renderModes();
  send({ type: "camera", mode });
}

function updateSliders() {
  $("speed-out").textContent = Number($("speed").value).toFixed(3);
  $("turn-out").textContent = Number($("turn").value).toFixed(1) + "×";
}

function send(message) {
  if (state.socket && state.socket.readyState === WebSocket.OPEN) state.socket.send(JSON.stringify(message));
}

function connect() {
  const socket = new WebSocket(`${location.protocol === "https:" ? "wss" : "ws"}://${location.host}/ws`);
  socket.binaryType = "arraybuffer";
  socket.onopen = () => refreshStatus();
  socket.onclose = () => {
    stopped();
    setStatus("offline", "");
    setTimeout(connect, 1500);
  };
  socket.onmessage = (event) => (typeof event.data === "string" ? onMessage(JSON.parse(event.data)) : onFrame(event.data));
  state.socket = socket;
}

function onMessage(m) {
  if (m.type === "started") state.maxFrames = m.max_frames;
  else if (m.type === "progress") {
    const eta = ((m.ms / m.step) * (m.steps - m.step)) / 1000;
    setOverlay(`${m.step} / ${m.steps} · ${eta.toFixed(0)} s`, true);
    $("hud-step").textContent = `${(m.ms / m.step).toFixed(0)} ms`;
  } else if (m.type === "clip") {
    state.clip = { frames: [], count: m.count };
    canvas.width = m.resolution[1];
    canvas.height = m.resolution[0];
    $("stat-fps").textContent = (m.count / (m.ms / 1000)).toFixed(2);
    $("stat-latency").textContent = `${(m.ms / 1000).toFixed(1)} s`;
    $("hud-gen").textContent = `${(m.ms / 1000).toFixed(1)} s`;
    $("stat-horizon").textContent = m.count;
  } else if (m.type === "step") {
    const rate = m.count / (m.ms / 1000);
    state.genFps = state.genFps ? 0.7 * state.genFps + 0.3 * rate : rate;
    $("hud-gen").textContent = `${state.genFps.toFixed(1)} fps`;
    $("hud-step").textContent = `${m.ms.toFixed(0)} ms`;
    $("stat-fps").textContent = state.genFps.toFixed(1);
    $("stat-latency").textContent = `${m.ms.toFixed(0)} ms`;
    for (const p of m.path) addPose(p);
    drawMinimap();
  } else if (m.type === "busy") {
    setMessage("GPU busy.", true);
    stopped();
  } else if (m.type === "error") {
    setMessage(m.message, true);
    setOverlay(m.message);
  } else if (m.type === "end") setMessage(m.message);
  else if (m.type === "stopped") stopped();
}

function onFrame(buffer) {
  const index = new DataView(buffer).getUint32(0, true);
  const blob = new Blob([buffer.slice(4)], { type: "image/jpeg" });
  const clip = state.clip;
  state.decoding = state.decoding
    .then(() => createImageBitmap(blob))
    .then((bitmap) => (clip ? (clip.frames[index] = bitmap) : state.queue.push({ index, bitmap })));
}

function drawClip(now) {
  const { frames, count } = state.clip;
  if (frames.filter(Boolean).length < count || now - state.lastDraw < 1000 / CLIP_FPS) return;
  ctx.drawImage(frames[state.frame % count], 0, 0, canvas.width, canvas.height);
  state.lastDraw = now;
  state.frame += 1;
  $("hud-frame").textContent = ((state.frame - 1) % count) + 1;
  setLive(true);
}

function playbackInterval() {
  const choice = $("fps").value;
  const fps = choice === "auto" ? Math.min(60, Math.max(4, state.genFps || 16)) : Number(choice);
  const backlog = state.queue.length > 30 ? 1.25 : state.queue.length > 18 ? 1.1 : 1;
  return 1000 / (fps * backlog);
}

function draw(now) {
  const interval = playbackInterval();
  if (state.clip) drawClip(now);
  else if (state.queue.length && now - state.lastDraw >= interval) {
    const { index, bitmap } = state.queue.shift();
    ctx.drawImage(bitmap, 0, 0, canvas.width, canvas.height);
    bitmap.close();
    state.lastDraw = now - state.lastDraw > 3 * interval ? now : state.lastDraw + interval;
    state.frame = index + 1;
    $("hud-frame").textContent = state.frame;
    if (state.maxFrames) $("stat-horizon").textContent = state.maxFrames - state.frame;
    setLive(true);
    send({ type: "played", frame: index });
  }
  $("hud-buffer").textContent = state.queue.length;
  requestAnimationFrame(draw);
}

function addPose([x, z, yaw]) {
  const last = state.path[state.path.length - 1];
  if (last) state.distance += Math.hypot(x - last[0], z - last[1]);
  state.path.push([x, z, yaw]);
  $("stat-dist").textContent = state.distance.toFixed(2);
}

function drawMinimap() {
  const map = $("minimap");
  const g = map.getContext("2d");
  const w = map.width, h = map.height, pad = 22;
  g.clearRect(0, 0, w, h);
  g.strokeStyle = "rgba(255,255,255,0.06)";
  for (let i = 1; i < 6; i++) {
    g.beginPath(); g.moveTo((i * w) / 6, 0); g.lineTo((i * w) / 6, h); g.stroke();
    g.beginPath(); g.moveTo(0, (i * h) / 6); g.lineTo(w, (i * h) / 6); g.stroke();
  }
  if (!state.path.length) return;
  const xs = state.path.map((p) => p[0]), zs = state.path.map((p) => p[1]);
  const cx = (Math.min(...xs) + Math.max(...xs)) / 2, cz = (Math.min(...zs) + Math.max(...zs)) / 2;
  const span = Math.max(Math.max(...xs) - Math.min(...xs), Math.max(...zs) - Math.min(...zs), 0.5);
  const s = (w - 2 * pad) / span;
  const px = (x) => w / 2 + (x - cx) * s, pz = (z) => h / 2 - (z - cz) * s;
  const accent = getComputedStyle(document.documentElement).getPropertyValue("--accent");
  g.lineWidth = 2;
  g.strokeStyle = accent;
  g.shadowColor = accent;
  g.shadowBlur = 8;
  g.beginPath();
  state.path.forEach(([x, z], i) => (i ? g.lineTo(px(x), pz(z)) : g.moveTo(px(x), pz(z))));
  g.stroke();
  g.shadowBlur = 0;
  const [x, z, yaw] = state.path[state.path.length - 1];
  g.save();
  g.translate(px(x), pz(z));
  g.rotate(yaw);
  g.fillStyle = "#fff";
  g.beginPath(); g.moveTo(0, -8); g.lineTo(5, 5); g.lineTo(-5, 5); g.closePath(); g.fill();
  g.restore();
  g.fillStyle = "rgba(255,255,255,0.5)";
  g.font = "10px ui-monospace, monospace";
}

function start() {
  const prompt = $("prompt").value.trim();
  if (!prompt) return setMessage("Prompt is empty.", true);
  if (state.clip) state.clip.frames.forEach((b) => b && b.close());
  state.clip = null;
  canvas.width = 864;
  canvas.height = 480;
  setLive(false);
  state.queue = [];
  state.path = [];
  state.distance = 0;
  state.genFps = 0;
  state.frame = 0;
  state.lastDraw = 0;
  drawMinimap();
  setMessage("");
  setOverlay("", true);
  const message = {
    type: "start",
    model: state.model,
    prompt,
    seed: Number($("seed").value) || 0,
    kernels: $("kernels").checked,
    camera: { mode: state.mode, speed: Number($("speed").value), turn: Number($("turn").value) },
    ...state.options,
  };
  if (state.upload) message.image = state.upload;
  else message.preset = state.preset;
  send(message);
  state.running = true;
  $("start").textContent = isT2V() ? "Regenerate" : "Restart";
  $("stop").disabled = false;
  $("record").disabled = false;
}

function stop() {
  send({ type: "stop" });
}

function stopped() {
  state.running = false;
  const t2v = state.config && isT2V();
  $("start").textContent = t2v ? "Generate" : "Explore";
  $("stop").disabled = true;
  if (state.recorder && !state.clip) toggleRecord();
  $("record").disabled = !state.clip;
  if (!state.frame && !state.clip) {
    setLive(false);
    setOverlay("");
  }
}

function toggleRecord() {
  if (state.recorder) {
    state.recorder.stop();
    state.recorder = null;
    $("record").classList.remove("recording");
    $("record").textContent = "● Record";
    return;
  }
  const chunks = [];
  const recorder = new MediaRecorder(canvas.captureStream(30), { mimeType: "video/webm;codecs=vp9", videoBitsPerSecond: 12e6 });
  recorder.ondataavailable = (e) => chunks.push(e.data);
  recorder.onstop = () => {
    const a = el("a", { href: URL.createObjectURL(new Blob(chunks, { type: "video/webm" })), download: `pixvid_${state.model}_${Date.now()}.webm` });
    a.click();
  };
  recorder.start();
  state.recorder = recorder;
  $("record").classList.add("recording");
  $("record").textContent = "■ Stop recording";
}

function updateKeys() {
  const move = [0, 0, 0], look = [0, 0];
  for (const code of state.pressed) {
    const [kind, axis, sign] = KEYS[code];
    (kind === "move" ? move : look)[axis] += sign;
  }
  document.querySelectorAll("kbd[data-k]").forEach((k) => k.classList.toggle("down", state.pressed.has(k.dataset.k)));
  send({ type: "control", move, look });
}

function onKey(event, down) {
  if (!(event.code in KEYS) || event.target.closest("textarea, input, select")) return;
  event.preventDefault();
  if (down === state.pressed.has(event.code)) return;
  down ? state.pressed.add(event.code) : state.pressed.delete(event.code);
  updateKeys();
}

function setStatus(kind, text) {
  $("conn").className = "pill " + kind;
  $("conn").querySelector("b").textContent = text || kind;
}

async function refreshStatus() {
  try {
    const config = await (await fetch("/api/config")).json();
    if (!state.config) init(config);
    state.config.ready = config.ready;
    if (!config.ready) setStatus("warn", "warming up");
    else if (config.busy && !state.running) setStatus("warn", "busy");
    else setStatus("ok", "ready");
    $("start").disabled = !config.ready;
  } catch {
    setStatus("", "offline");
  }
}

function init(config) {
  state.config = config;
  $("kernels").checked = config.kernels.enabled;
  $("kernels").disabled = !config.kernels.available;
  $("gpu").textContent = `${config.gpu} · ${config.resolution[0]}×${config.resolution[1]}`;
  state.preset = config.presets[0].name;
  state.t2vPreset = config.t2v_presets[0]?.name;
  renderModes();
  selectModel(config.models[0].name);
}

$("speed").oninput = () => (updateSliders(), send({ type: "camera", speed: Number($("speed").value) }));
$("turn").oninput = () => (updateSliders(), send({ type: "camera", turn: Number($("turn").value) }));
$("start").onclick = start;
$("stop").onclick = stop;
$("record").onclick = toggleRecord;
$("fullscreen").onclick = () => $("viewport").requestFullscreen();
window.addEventListener("keydown", (e) => onKey(e, true));
window.addEventListener("keyup", (e) => onKey(e, false));
window.addEventListener("blur", () => (state.pressed.clear(), updateKeys()));

refreshStatus();
setInterval(refreshStatus, 3000);
connect();
requestAnimationFrame(draw);
