# Copyright 2026 Roblox Corporation
# SPDX-License-Identifier: Apache-2.0

"""Read the model config from a release ``config.json``."""

import dataclasses


def config_from_release(release: dict, config_class):
    """The config for a release ``config.json``: the named preset, checked against the file's own fields.

    A preset name this version of PixVid does not know (a newer release) falls back to the fields in the file. A known
    preset whose fields differ from the file means the weights and this code are not from the same release; that is an
    error, because loading would fail or silently build a different model.
    """
    import pixvid

    fields = {k: tuple(v) if isinstance(v, list) else v for k, v in release["config"].items()}
    config = config_class(**fields)
    preset = getattr(pixvid, str(release.get("preset")), None)
    if isinstance(preset, config_class):
        if dataclasses.asdict(preset) != dataclasses.asdict(config):
            raise ValueError(
                f"config.json names the preset {release['preset']}, but its fields differ from "
                f"pixvid.{release['preset']}. The weights and this version of PixVid are from different releases; "
                "update PixVid."
            )
        return preset
    return config
