import numpy as np
import pytest
import torch

from rho_tts.postprocess import quality


class Scorer:
    def __init__(self):
        self.widths = []

    def cpu(self):
        return self

    def __call__(self, wave, rate):
        self.widths.append(len(wave))
        return wave[:, 0] + 3


def test_batch_order_tail_and_short_input(monkeypatch):
    model = Scorer()
    monkeypatch.setattr(quality, '_load', lambda: model)
    audio = np.linspace(.1, .2, 4 * quality.RATE + 8, dtype=np.float32)
    single = quality.window_scores(audio, quality.RATE)
    model.widths.clear()
    assert quality.window_scores(audio, quality.RATE, batch_size=4) == single
    assert model.widths == [4, 2]
    assert quality.window_scores(audio[:8000], quality.RATE, batch_size=8) == [(0., 3.1)]


def test_cancel_between_batches(monkeypatch):
    model = Scorer()
    monkeypatch.setattr(quality, '_load', lambda: model)

    def cancel():
        if model.widths:
            raise RuntimeError('stopped')

    with pytest.raises(RuntimeError, match='stopped'):
        quality.window_scores(np.ones(80000), quality.RATE, batch_size=2, cancel=cancel)
    assert model.widths == [2]


def test_cuda_failure_does_not_damage_cpu_model(monkeypatch):
    model = Scorer()
    monkeypatch.setattr(quality, '_load', lambda: model)

    def fail(self, device):
        raise torch.cuda.OutOfMemoryError('full')

    monkeypatch.setattr(Scorer, 'to', fail, raising=False)
    with pytest.raises(torch.cuda.OutOfMemoryError):
        quality.window_scores(np.ones(32000), quality.RATE, device='cuda')
    assert quality.window_scores(np.ones(32000), quality.RATE) == [(0., 4.)]


def test_full_predecessor_prosody_computed_once(monkeypatch):
    from rho_tts import continuity as c
    calls = []
    monkeypatch.setattr(c, 'voice_features', lambda x: calls.append(len(x)) or {'pitch_hz': 110})
    monkeypatch.setattr(c, '_features', lambda x, sr: (None, 0))
    monkeypatch.setattr(c, '_read', lambda path: np.ones(64000))
    validator = c.ContinuityValidator(c.ContinuityConfig(previous_audio='last.wav'))
    assert validator._last_voice() == validator._anchors()[-1]
    assert calls == [64000]


def test_borderline_listen_decision_uses_serial_cpu(monkeypatch):
    class Borderline(Scorer):
        def to(self, device):
            return self

        def __call__(self, wave, rate):
            self.widths.append(len(wave))
            return [3.891, 4.1] if len(wave) == 2 else [3.89]

    model = Borderline()
    monkeypatch.setattr(quality, '_load', lambda: model)
    monkeypatch.setattr(torch.Tensor, 'to', lambda self, device: self)
    scores = quality.window_scores(np.ones(40000), 16000, device='cuda', batch_size=8, verify_threshold=3.89)
    assert scores == [(0., 3.89), (.5, 4.1)]
    assert model.widths == [2, 1]
