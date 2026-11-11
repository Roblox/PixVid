# Copyright 2026 Roblox Corporation
# SPDX-License-Identifier: Apache-2.0

"""Find model files: a local folder, or a Hugging Face repo id with a subfolder.

``huggingface_hub`` is imported only when something has to be downloaded.
"""

import json
import os

import torch

# The Hugging Face repo that holds the four PixVid models, one folder per model.
HF_REPO_ID = "Roblox/PixVid"

# The umT5 text encoder and its tokenizer are not part of PixVid; they come from the Wan2.1 release.
TEXT_ENCODER_REPO_ID = "Wan-AI/Wan2.1-T2V-14B"
TEXT_ENCODER_FILE = "models_t5_umt5-xxl-enc-bf16.pth"
TOKENIZER_FOLDER = "google/umt5-xxl"


def _download(repo_id: str, patterns: list[str]) -> str:
    """Download only the files that match ``patterns`` (cached) and return the local snapshot folder."""
    from huggingface_hub import snapshot_download

    return snapshot_download(repo_id, allow_patterns=patterns)


def resolve_model_path(model_path: str | None, subfolder: str | None) -> str:
    """The local folder (or ``.safetensors`` file) that holds a model.

    ``model_path`` is a local folder, a local ``.safetensors`` file, or a Hugging Face repo id (``None`` means
    ``HF_REPO_ID``). With ``subfolder``, the model is ``model_path/subfolder``: a local folder if that exists, else
    that subfolder of the repo, downloaded without the other models.
    """
    model_path = HF_REPO_ID if model_path is None else model_path
    local = os.path.join(model_path, subfolder) if subfolder else model_path
    if os.path.exists(local):
        return local
    if not subfolder:
        raise ValueError(
            f"{model_path!r} is not a local folder or file. To load from a Hugging Face repo id, "
            f"also pass the model's folder in it, for example subfolder='t2v-14b-480p'."
        )
    snapshot = _download(model_path, [f"{subfolder}/*"])
    folder = os.path.join(snapshot, subfolder)
    if not os.path.isdir(folder):
        raise FileNotFoundError(f"The repo {model_path!r} has no folder {subfolder!r}.")
    return folder


def resolve_text_encoder(text_encoder_path: str | None, tokenizer_path: str | None) -> tuple[str, str]:
    """The text encoder weights and tokenizer folder; any that is not given is downloaded from Wan2.1."""
    patterns = []
    if text_encoder_path is None:
        patterns.append(TEXT_ENCODER_FILE)
    if tokenizer_path is None:
        patterns.append(f"{TOKENIZER_FOLDER}/*")
    if patterns:
        snapshot = _download(TEXT_ENCODER_REPO_ID, patterns)
        text_encoder_path = text_encoder_path or os.path.join(snapshot, TEXT_ENCODER_FILE)
        tokenizer_path = tokenizer_path or os.path.join(snapshot, TOKENIZER_FOLDER)
    return text_encoder_path, tokenizer_path


def read_release_config(model_path: str, expected_type: str) -> dict:
    """The release ``config.json`` next to the weights, checked to be for the right kind of model."""
    folder = model_path if os.path.isdir(model_path) else os.path.dirname(model_path)
    path = os.path.join(folder, "config.json")
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"No config.json in {folder!r}. Pass the config explicitly, for example config=T2V_14B_480P."
        )
    with open(path) as f:
        release = json.load(f)
    if release.get("model_type") != expected_type:
        raise ValueError(f"{path} is for model_type {release.get('model_type')!r}, expected {expected_type!r}.")
    return release


def default_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")
