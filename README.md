# PixVid: Video Generation in Pixel Space

[Paper (arXiv:2611.17336)](https://arxiv.org/abs/2611.17336) | [Project Page](https://chenshuo20.github.io/PixVid/) | [Weights (Hugging Face)](https://huggingface.co/Roblox/PixVid)

PixVid generates video directly in pixel space. It keeps a pretrained latent video diffusion transformer and replaces the VAE with a convolutional head that renders the transformer's output into pixels.

This repository has the inference code and an interactive demo for four PixVid models: a camera-controlled world model (`world-model-5b`, built on Wan2.2-5B) and three text-to-video models (`t2v-14b-480p`, `t2v-14b-960p` and `t2v-1p3b-480p`, built on Wan2.1).

| Model | Config | Output | Sampling |
| --- | --- | --- | --- |
| `world-model-5b` | `WORLD_MODEL_5B` | 480x864, frame by frame, one camera pose per frame | 4 steps, shift 5 |
| `t2v-14b-480p` | `T2V_14B_480P` | 21 frames, 480x832 | Euler, 50 steps, CFG 4, shift 11 |
| `t2v-14b-960p` | `T2V_14B_960P` | 21 frames, 960x1664 | Euler, 50 steps, CFG 4, shift 22 |
| `t2v-1p3b-480p` | `T2V_1P3B_480P` | 21 frames, 480x832 | Euler, 50 steps, CFG 4, shift 15 |

## Installation

PixVid needs Python 3.10 or newer and PyTorch 2.10 or newer. It runs on any CUDA GPU with plain PyTorch operators:

```bash
git clone https://github.com/Roblox/PixVid.git
cd PixVid
pip install -e .
```

On Blackwell GPUs (compute capability 10.x, for example B200) the optional kernels make it faster; see [Kernels](#kernels).

## Weights

The four models are on Hugging Face at [Roblox/PixVid](https://huggingface.co/Roblox/PixVid), one folder per model. The text encoder and tokenizer are not part of PixVid; they come from [Wan-AI/Wan2.1-T2V-14B](https://huggingface.co/Wan-AI/Wan2.1-T2V-14B).

```bash
hf download Roblox/PixVid --include "world-model-5b/*" --local-dir weights
hf download Roblox/PixVid --include "t2v-14b-480p/*" --local-dir weights
hf download Roblox/PixVid --include "t2v-14b-960p/*" --local-dir weights
hf download Roblox/PixVid --include "t2v-1p3b-480p/*" --local-dir weights
hf download Wan-AI/Wan2.1-T2V-14B models_t5_umt5-xxl-enc-bf16.pth --local-dir weights
hf download Wan-AI/Wan2.1-T2V-14B --include "google/umt5-xxl/*" --local-dir weights
```

Each PixVid folder holds safetensors shards listed in a `model.safetensors.index.json` (a folder with a single `model.safetensors` works too). The tensor names are exactly the names in the model's `state_dict()`, so they load with `strict=True`. Each folder also has a `config.json` that names the model's preset (for example `T2V_14B_480P`) and lists its fields; `from_pretrained` reads it when you do not pass a config. Pass the folder as `model_path`. A single `.safetensors` file works only for an unsharded model.

## Python

World model: an input image, a prompt and one camera-to-world pose per output frame. `image.png` below is any RGB image; this repository has eight, for example `pixvid/presets/world_model_5b/scene_1.png`.

```python
import numpy as np
import PIL.Image
import torch
from pixvid import WorldModelPipeline

pipe = WorldModelPipeline.from_pretrained(
    "weights/world-model-5b",
    "weights/models_t5_umt5-xxl-enc-bf16.pth",
    "weights/google/umt5-xxl",
    torch.device("cuda"),
)
image = torch.from_numpy(np.array(PIL.Image.open("image.png").convert("RGB").resize((864, 480)))).permute(2, 0, 1)[None]
c2w = torch.eye(4).repeat(1, 21, 1, 1)  # float32 [1, F, 4, 4] camera-to-world poses, one per output frame
c2w[0, :, 2, 3] = torch.arange(21) * 0.1  # here: a camera that moves forward along +z, 0.1 units per frame
video = pipe(image, ["a prompt"], c2w)  # uint8 [1, 21, 3, 480, 864]; frame 0 is the input image
```

### Camera poses of the world model

`c2w` is a float32 tensor `[B, F, 4, 4]` with one pose per output frame. Index 0 is the camera that took the input image.

- **Axes.** OpenCV style, right-handed: x points right, y points down, z points forward along the viewing direction. Column 2 of a pose's rotation is the direction the camera looks in. With the identity rotation, as in the example above, moving forward means an increasing z translation; for a rotated camera, move along column 2. OpenGL poses (y up, camera looking down -z) need the camera's y and z axes flipped first: right-multiply each pose by `diag(1, -1, -1, 1)`.
- **Direction.** The matrices are camera-to-world (they map camera coordinates to world coordinates), not world-to-camera. Invert them if you have world-to-camera extrinsics.
- **Reference frame.** Only the motion relative to frame 0 matters. The pipeline multiplies every pose by the inverse of pose 0, so frame 0 does not have to be the identity and the world's origin and orientation are free. The bundled presets, for example, start far from the origin.
- **Scale.** Translation is in the units of your world coordinates, and the model reads the scale directly from the numbers; the code does not rescale it. How the training trajectories were scaled is not recorded in this repository, so use the bundled presets (`pixvid/presets/world_model_5b/presets.json`) as the reference: they move between 0 and 0.27 units per frame, and the demo walks at 0.02 to 0.18 per frame.
- **Intrinsics.** Fixed, not an input: a pinhole camera with a focal length of 969.7 px at 1920x1080 (about 89 degrees across and 58 degrees up and down) and the principal point at the image centre.

Text-to-video (Euler, 50 steps, CFG 4, 21 frames):

```python
import torch
from pixvid import T2V_14B_480P, TextToVideoPipeline

pipe = TextToVideoPipeline.from_pretrained(
    "weights/t2v-14b-480p",
    config=T2V_14B_480P,  # optional: the folder's config.json names the preset
    text_encoder_path="weights/models_t5_umt5-xxl-enc-bf16.pth",
    tokenizer_path="weights/google/umt5-xxl",
    device=torch.device("cuda"),
)
video = pipe(["a prompt"], seed=0)  # uint8 [1, 21, 3, 480, 832]
```

Use `T2V_14B_960P` or `T2V_1P3B_480P` with their folders for the other two models. Models and the text encoder run in bfloat16; the normalization layers, the modulation and time embedding, and the colour statistics stay in float32.

### Loading by repo id

`from_pretrained` also takes a Hugging Face repo id and the model's folder in it. It reads the preset from the folder's `config.json`, so you do not pass a config, and it downloads only that model's files. If you leave out the text encoder and tokenizer paths, it downloads just those two from Wan-AI/Wan2.1-T2V-14B.

```python
import torch
from pixvid import TextToVideoPipeline, WorldModelPipeline

t2v = TextToVideoPipeline.from_pretrained("Roblox/PixVid", subfolder="t2v-14b-480p", device=torch.device("cuda"))
world = WorldModelPipeline.from_pretrained("Roblox/PixVid", subfolder="world-model-5b", device=torch.device("cuda"))
```

A local folder laid out like the repo works the same way: `from_pretrained("weights", subfolder="t2v-14b-480p")`. The repo id is the constant `pixvid.HF_REPO_ID`, which is also the default for `model_path`.

## Requirements

Measured with the examples above (batch 1, seed 0, bfloat16, 21 output frames, the default steps), with the model and the umT5 text encoder on one GPU. Peak memory is `torch.cuda.max_memory_allocated()` and includes the text encoder. "Kernels on" is the first generation on a machine that has not run the kernels before, so it includes the kernel compile.

On one NVIDIA B200:

| Model | Download | Peak GPU memory, kernels off / on | Generation, kernels off | Generation, kernels on (first run on a machine) |
| --- | --- | --- | --- | --- |
| `world-model-5b` | 9.8 GiB | 32.9 / 32.9 GiB | 8.5 s | 360 s |
| `t2v-1p3b-480p` | 2.8 GiB | 25.9 / 25.9 GiB | 51 s | 458 s |
| `t2v-14b-480p` | 28 GiB | 54.7 / 54.7 GiB | 215 s | 1145 s |
| `t2v-14b-960p` | 29 GiB | 57.0 / 60.4 GiB | 260 s | 1217 s |

Loading a model from local disk took 12 to 17 s. The umT5 text encoder is a further download of about 11 GiB.

On a machine that has not run the kernels before, the first call with kernels on compiles them, so as the table shows it takes about 6 minutes for the world model, 8 for the 1.3B model and 19 to 20 for the 14B models, nearly all of it compile time. The compiled kernels are kept on disk and later processes reuse them: on a machine that had already compiled them, loading the 1.3B and world models and generating one video from each took 70 s in total with kernels on. On a one-off generation on a new machine the plain path is therefore faster; the kernels pay off for repeated use, as in the demo. This table has no timing for runs that reuse the compiled kernels.

On one NVIDIA H200 (no kernels, plain PyTorch only): `world-model-5b` took 6.8 s and 32.9 GiB, `t2v-1p3b-480p` took 80 s and 25.9 GiB. The 14B models were not run there. Nothing here was measured on other GPUs, so check that your GPU has at least the peak memory above.

## Interactive demo

```bash
python -m pixvid._ui \
  --world-model weights/world-model-5b \
  --t2v-14b-480p weights/t2v-14b-480p \
  --t2v-14b-960p weights/t2v-14b-960p \
  --t2v-1p3b-480p weights/t2v-1p3b-480p \
  --text-encoder weights/models_t5_umt5-xxl-enc-bf16.pth \
  --tokenizer weights/google/umt5-xxl \
  --port 8000
```

`pixvid-demo` is a shortcut for `python -m pixvid._ui`. Then open `http://127.0.0.1:8000`. Leave out any model you do not have. Every model you pass is loaded onto the GPU at once, so pass only the ones that fit in your GPU memory (see Requirements; the four models and the text encoder together need about 80 GiB of weights alone). Each start runs a warm-up pass on every loaded model, which takes a while, and the first run on a machine with kernels on also compiles the kernels; pass `--no-warmup` to skip it. The server listens on `127.0.0.1` only; pass `--host 0.0.0.0` to open it to the network. The page loads nothing from other hosts.

## Kernels

PixVid has two paths.

- **Plain PyTorch**, for everyone. Every operation is a PyTorch operator, and attention is `scaled_dot_product_attention`. It runs on any CUDA GPU, needs no extra install, and works on Python 3.10 and newer.
- **Kernels**, for B200 and newer GPUs (compute capability 10 or newer). Custom fused kernels (CuTe DSL and quack: GEMM, norm and rotary kernels), CUDA graphs for the world model, and FlashAttention 4 for attention. They are faster. The results differ from the plain path only by bf16 rounding.

One switch picks the path: the context manager `pixvid.use_kernels(...)` or the environment variable `PIXVID_KERNELS`.

| `with pixvid.use_kernels(...)` | `PIXVID_KERNELS` | Meaning |
| --- | --- | --- |
| `None` | `auto`, or unset (the default) | Kernels when the GPU has compute capability 10 or newer and the extra's libraries import. Plain PyTorch otherwise. |
| `True` (the default argument) | `1` | Kernels. Raises an error if the GPU is older than compute capability 10 or the extra is not installed. |
| `False` | `0` | Plain PyTorch. |

```python
import pixvid

with pixvid.use_kernels(False):  # plain PyTorch, on any GPU
    video = pipe(["a prompt"], seed=0)
print(pixvid.kernels_enabled())  # which path the automatic setting chose
```

To get the kernels, use PyTorch 2.12 (CUDA 13) and Python 3.11 or newer:

```bash
pip install "torch==2.12.*" torchvision --index-url https://download.pytorch.org/whl/cu130
pip install --pre ".[kernels]"  # add -e for an editable install
```

The extra pins `nvidia-cutlass-dsl[cu13]==4.7.0`, `quack-kernels==0.6.5` and `flash-attn-4[cu13]==4.0.0b33`, the versions the kernels were written and tested with. FlashAttention 4 is published only as beta releases, hence `--pre`. On Python 3.10 the extra installs nothing, because `quack-kernels` does not work there. `nvidia-cutlass-dsl` is under the NVIDIA Software License Agreement, not an open-source license; read it before you install the extra. The demo's Kernels toggle follows the same switch.

## Checks

```bash
pip install -e ".[dev]"
ruff check .
python scripts/license_headers.py --check
```

## Credits

- [Wan2.1](https://github.com/Wan-Video/Wan2.1) and [Wan2.2](https://github.com/Wan-Video/Wan2.2) for the latent video models PixVid starts from, and for the umT5 text encoder and tokenizer it uses.
- [SolarWM](https://huggingface.co/junchaoh-cs/SolarWM-Wan2.2-5B) (SolarWM-5B, built on Wan2.2-TI2V-5B), the checkpoint the PixVid world model was finetuned from. SolarWM states: "SolarWM code is released under Apache-2.0. Model weights and bundled backbone assets remain subject to the license and notices included in each release directory; they are not relicensed by SolarWM." The PixVid weights are released under Apache-2.0.

## Citation

```bibtex
@article{song2026back,
  title   = {Back to Pixels: Lifting Latent Video Diffusion into Pixel Space},
  author  = {Song, Yanke and Chen, Shuo and Rockwell, Chris and
             He, Guande and Liu, Nan and Xie, Desai and
             Gu, Tianpei and Park, Yong-Hyun and {V S}, Aryan and
             Menn, Dennis Yuren and Yang, Ming-Hsuan and Huang, Xun},
  journal = {arXiv preprint arXiv:2611.17336},
  year    = {2026}
}
```

## License

This repository is licensed under the Apache License, Version 2.0, Copyright 2026 Roblox Corporation; see `LICENSE` for the full license text. Code adapted from other projects and the third-party models you download keep their own licenses; see `NOTICE`.
