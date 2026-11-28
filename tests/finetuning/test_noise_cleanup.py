from io import BytesIO

import numpy as np
import soundfile as sf

from rho_tts.finetuning.noise import quiet_noise_cleanup


def test_cleanup_attenuates_stable_pause_and_preserves_speech(tmp_path):
    rate = 24000
    time = np.arange(rate * 4) / rate
    voice = (0.13 * np.sin(2 * np.pi * 200 * time)).astype(np.float32)
    voiced_path = tmp_path / "continuous.wav"
    sf.write(voiced_path, voice, rate, subtype="FLOAT")
    assert quiet_noise_cleanup(voiced_path) == (None, {"status": "no_safe_pause"})

    waveform = voice.copy()
    pause = slice(rate, 2 * rate)
    waveform[pause] = np.random.default_rng(7).normal(0, 0.001, rate)
    source = tmp_path / "with-pause.wav"
    sf.write(source, waveform, rate, subtype="FLOAT")
    replacement, report = quiet_noise_cleanup(source)
    cleaned, sample_rate = sf.read(BytesIO(replacement), dtype="float32")
    assert sample_rate == rate and len(cleaned) == len(waveform)
    assert report["intervals_s"] == [[1.1, 1.9]]
    np.testing.assert_array_equal(cleaned[: int(1.1 * rate)], waveform[: int(1.1 * rate)])
    np.testing.assert_array_equal(cleaned[int(1.9 * rate) :], waveform[int(1.9 * rate) :])
    center = slice(int(1.3 * rate), int(1.7 * rate))
    np.testing.assert_allclose(cleaned[center], waveform[center] * 10 ** (-6 / 20), rtol=1e-6)
