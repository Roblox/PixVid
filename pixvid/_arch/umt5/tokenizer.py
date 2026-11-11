# Copyright 2026 Roblox Corporation
# SPDX-License-Identifier: Apache-2.0
#
# Portions adapted from Wan2.1 (https://github.com/Wan-Video/Wan2.1) and Wan2.2
# (https://github.com/Wan-Video/Wan2.2), Copyright 2024-2025 The Alibaba Wan Team Authors, licensed
# under the Apache License, Version 2.0; modified by Roblox.

import html
import re

import torch


def clean_text(text: str) -> str:
    import ftfy

    text = ftfy.fix_text(text)
    text = html.unescape(html.unescape(text)).strip()
    return re.sub(r"\s+", " ", text).strip()


class umt5_tokenizer:
    def __init__(self, path: str, text_len: int):
        from transformers import AutoTokenizer

        self._tokenizer = AutoTokenizer.from_pretrained(path)
        self._text_len = text_len

    def __call__(self, texts: list[str]) -> tuple[torch.Tensor, torch.Tensor]:
        out = self._tokenizer(
            [clean_text(t) for t in texts],
            return_tensors="pt",
            padding="max_length",
            truncation=True,
            max_length=self._text_len,
            add_special_tokens=True,
        )
        return out.input_ids, out.attention_mask
