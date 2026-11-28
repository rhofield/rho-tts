"""Use the same optional processing for clip preview and dataset freeze."""

from io import BytesIO

import numpy as np
import soundfile as sf

from .loudness import EDGE_LIMIT_DB, edge_levels, leveled_audio
from .noise import quiet_noise_cleanup


def process_audio(path, *, clean_noise=False, level_loudness=False):
    replacement = None
    report = {}
    if clean_noise:
        replacement, report["noise_cleanup"] = quiet_noise_cleanup(path)
    if level_loudness:
        leveled, report["loudness_leveling"] = leveled_audio(BytesIO(replacement) if replacement else path)
        if leveled is not None:
            return leveled, report
    if replacement is not None:
        original = edge_levels(*sf.read(path))
        cleaned = edge_levels(*sf.read(BytesIO(replacement)))
        if (
            original is not None
            and np.max(np.abs(original[2])) <= EDGE_LIMIT_DB
            and (cleaned is None or np.max(np.abs(cleaned[2])) > EDGE_LIMIT_DB)
        ):
            report["noise_cleanup"] = {"status": "kept_original"}
            if level_loudness:
                _, report["loudness_leveling"] = leveled_audio(path)
            return None, report
    return replacement, report
