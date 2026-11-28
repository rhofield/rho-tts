"""Frame levels and a speech threshold for post-processing."""

import numpy as np

# Normalized audio below this level is too quiet to count as speech.
SPEECH_FLOOR_DB = -70.0


def centered_frame_db(samples, hop):
    import librosa

    rms = librosa.feature.rms(y=samples, frame_length=2 * hop, hop_length=hop)[0]
    return 20 * np.log10(rms + 1e-9)


def speech_threshold_db(levels_db, range_db):
    """Use the louder frames to estimate speech level even in pause-heavy audio."""
    candidate_floor = max(SPEECH_FLOOR_DB, float(levels_db.max()) - range_db)
    candidates = levels_db[levels_db >= candidate_floor]
    if candidates.size == 0:
        return SPEECH_FLOOR_DB
    return max(SPEECH_FLOOR_DB, float(np.percentile(candidates, 90)) - range_db)
