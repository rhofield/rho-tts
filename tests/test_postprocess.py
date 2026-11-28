"""Post-processing steps, the chain and the registry; enhancers run against a fake subprocess."""

import dataclasses
import os
import subprocess
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier, Lock

import numpy as np
import pytest

sf = pytest.importorskip("soundfile")
pytest.importorskip("librosa")

from rho_tts.postprocess import (  # noqa: E402
    STEPS,
    Chain,
    DeepFilter,
    PhraseLevel,
    ResembleEnhance,
    Step,
    TrimPauses,
    build_chain,
    build_step,
    enhance,
    local,
    quality,
    register,
)

RATE = 24000
EXECUTABLE_SUFFIX = ".exe" if os.name == "nt" else ""


def tone(seconds, db, hz=150.0):
    t = np.arange(int(seconds * RATE)) / RATE
    return (10 ** (db / 20) * np.sqrt(2) * np.sin(2 * np.pi * hz * t)).astype(np.float32)


def phrases_audio(levels_db, phrase_s=2.0, pause_s=.4):
    noise = np.random.default_rng(0).normal(0, 1e-4, int(pause_s * RATE)).astype(np.float32)
    parts = []
    for db in levels_db:
        parts += [tone(phrase_s, db), noise]
    return np.concatenate(parts)


def rms_db(x):
    return 20 * np.log10(np.sqrt(np.mean(np.asarray(x, dtype=np.float64) ** 2)) + 1e-12)


class TestRegistryAndChain:
    def test_every_builtin_step_is_registered_by_name(self):
        for cls in (TrimPauses, PhraseLevel, DeepFilter, ResembleEnhance):
            assert STEPS[cls.name] is cls

    def test_identity_has_name_version_and_parameters_but_not_local_paths(self):
        step = build_step({"step": "resemble_enhance", "python": "/a/python", "run_dir": "/w", "lambd": .9})
        identity = step.identity()
        assert identity["step"] == "resemble_enhance" and identity["version"] == ResembleEnhance.version
        assert identity["lambd"] == .9
        assert "python" not in identity and "run_dir" not in identity and "timeout_s" not in identity
        moved = build_step({"step": "resemble_enhance", "python": "/b/python", "run_dir": "/v", "lambd": .9})
        assert moved.identity() == identity

    def test_unknown_steps_and_parameters_are_named(self):
        with pytest.raises(ValueError, match="Unknown post-processing step 'louder'"):
            build_step({"step": "louder"})
        with pytest.raises(ValueError, match="target_dbfs.*Known:.*target_db"):
            build_step({"step": "phrase_level", "target_dbfs": -20})

    def test_chain_runs_steps_in_order_and_reports_each(self):
        @dataclasses.dataclass
        class Add(Step):
            name = "test_add"
            version = "v1"
            amount: float = 1.0

            def apply(self, samples, rate):
                return samples + self.amount, dict(added=self.amount)

        chain = Chain([Add(1.0), Add(2.0)])
        out, reports = chain(np.zeros(4), RATE)
        assert np.allclose(out, 3.0) and out.dtype == np.float32
        assert reports == [dict(step="test_add", report=dict(added=1.0)), dict(step="test_add", report=dict(added=2.0))]
        assert chain.identity() == [dict(step="test_add", version="v1", amount=1.0),
                                    dict(step="test_add", version="v1", amount=2.0)]

    def test_an_empty_chain_changes_nothing_and_is_falsy(self):
        chain = build_chain([])
        audio = tone(.5, -20)
        out, reports = chain(audio, RATE)
        assert not chain and np.array_equal(out, audio) and reports == []

    def test_cancel_runs_before_each_step(self):
        calls = []
        chain = build_chain([{"step": "phrase_level"}])

        def cancel():
            calls.append(1)
            raise RuntimeError("cancelled")
        with pytest.raises(RuntimeError, match="cancelled"):
            chain(tone(1, -20), RATE, cancel=cancel)
        assert calls == [1]

    def test_apply_file_mixes_channels_down_and_restores_them(self, tmp_path):
        stereo = np.stack([phrases_audio([-35, -27]), phrases_audio([-35, -27])], axis=1)
        sf.write(tmp_path / "in.wav", stereo, RATE)
        reports = build_chain([{"step": "phrase_level"}]).apply_file(tmp_path / "in.wav", tmp_path / "out.wav")
        out, rate = sf.read(tmp_path / "out.wav", always_2d=True)
        assert rate == RATE and out.shape == stereo.shape and reports[0]["report"]["status"] == "applied"

    def test_apply_file_uses_separate_staging_files_for_concurrent_calls(self, monkeypatch, tmp_path):
        first, second = tmp_path / "first.wav", tmp_path / "second.wav"
        destination = tmp_path / "output.wav"
        sf.write(first, np.full(RATE, .125), RATE)
        sf.write(second, np.full(RATE, .25), RATE)
        write = sf.write
        both_written = Barrier(2)
        write_lock = Lock()
        staging_paths = []

        def staged_write(path, *args, **kwargs):
            with write_lock:
                staging_paths.append(path)
                write(path, *args, **kwargs)
            both_written.wait(timeout=5)

        monkeypatch.setattr(sf, "write", staged_write)
        with ThreadPoolExecutor(max_workers=2) as pool:
            jobs = [pool.submit(Chain().apply_file, source, destination) for source in (first, second)]
            assert [job.result() for job in jobs] == [[], []]
        assert len(set(staging_paths)) == 2
        assert not any(path.exists() for path in staging_paths)
        result, rate = sf.read(destination)
        assert rate == RATE and len(result) == RATE
        assert np.all(result == .125) or np.all(result == .25)

    def test_mono_is_required(self):
        with pytest.raises(ValueError, match="mono"):
            build_chain([])(np.zeros((10, 2)), RATE)

    def test_a_name_cannot_be_registered_twice(self):
        @dataclasses.dataclass
        class Clash(Step):
            name = "phrase_level"
            version = "x"
        with pytest.raises(ValueError, match="already registered"):
            register(Clash)

    def test_local_fields_still_take_a_default(self):
        @dataclasses.dataclass
        class Located(Step):
            name = "test_located"
            version = "v1"
            where: str = local(default="/tmp")
        assert Located().identity() == dict(step="test_located", version="v1")


class TestPhraseLevel:
    def test_a_quiet_phrase_comes_up_to_the_target(self):
        audio = phrases_audio([-27, -32, -27])
        out, report = PhraseLevel()(audio, RATE)
        middle = slice(int(2.6 * RATE), int(4.2 * RATE))
        assert rms_db(out[middle]) == pytest.approx(-27, abs=1.0)
        assert report["status"] == "applied" and len(report["phrases"]) == 3

    def test_gain_is_bounded(self):
        out, _ = PhraseLevel(gain_limit_db=6)(phrases_audio([-27, -45, -27]), RATE)
        middle = slice(int(2.6 * RATE), int(4.2 * RATE))
        assert rms_db(out[middle]) == pytest.approx(-45 + 6, abs=.5)

    def test_peaks_are_never_raised_past_the_limit(self):
        out, _ = PhraseLevel(target_db=-3, gain_limit_db=12)(phrases_audio([-10, -10]), RATE)
        assert np.max(np.abs(out)) <= .98 + 1e-6

    def test_silence_stays_silent(self):
        audio = np.zeros(RATE, dtype=np.float32)
        out, _ = PhraseLevel()(audio, RATE)
        assert np.array_equal(out, audio)


class TestTrimPauses:
    def test_a_long_pause_is_cut_to_the_kept_length(self):
        audio = np.concatenate([tone(1, -20), np.zeros(int(3 * RATE), np.float32), tone(1, -20)])
        out, report = TrimPauses(max_pause_s=2.0, keep_pause_s=.7)(audio, RATE)
        assert len(out) / RATE == pytest.approx(2.7, abs=.08)
        assert report["shortened"][0]["before"] == pytest.approx(3.0, abs=.06)

    def test_a_pause_can_occupy_most_of_the_take(self):
        speech = tone(.5, -20)
        audio = np.concatenate((speech, np.zeros(11 * RATE, dtype=np.float32), speech))
        out, report = TrimPauses()(audio, RATE)
        assert len(out) / RATE == pytest.approx(1.7, abs=.08)
        assert len(report["shortened"]) == 1
        assert report["shortened"][0]["before"] == pytest.approx(11, abs=.06)

    def test_short_pauses_and_edge_silence_are_left_alone(self):
        audio = np.concatenate([np.zeros(RATE * 3, np.float32), tone(1, -20), np.zeros(RATE, np.float32),
                                tone(1, -20), np.zeros(RATE * 3, np.float32)])
        out, report = TrimPauses()(audio, RATE)
        assert len(out) == len(audio) and report["shortened"] == []


def fake_program(monkeypatch, make):
    """Stand in for an external enhancer: ``make(args)`` writes its output."""
    calls = []

    def run(args, **kwargs):
        calls.append(args)
        make(args)
        return subprocess.CompletedProcess(args, 0, "", "")
    monkeypatch.setattr(enhance.subprocess, "run", run)
    return calls


class TestResembleEnhance:
    @pytest.fixture
    def paths(self, tmp_path):
        python, weights = tmp_path / f"python{EXECUTABLE_SUFFIX}", tmp_path / "weights"
        python.touch()
        python.chmod(0o755)
        weights.mkdir()
        return dict(python=str(python), run_dir=str(weights))

    def test_output_keeps_rate_and_length_and_peaks_are_limited(self, monkeypatch, paths):
        import librosa

        def make(args):
            samples, rate = sf.read(args[3], dtype="float32")
            sf.write(args[4], 3 * librosa.resample(samples, orig_sr=rate, target_sr=44100)[:-20], 44100)
        calls = fake_program(monkeypatch, make)
        audio = tone(2, -12)
        out, report = ResembleEnhance(lambd=.9, **paths)(audio, RATE)
        assert len(out) == len(audio) and np.max(np.abs(out)) <= .98 + 1e-3
        assert report["peak_scaled"] < 1
        assert calls[0][1] == "-I" and calls[0][6:10] == ["0.9", "64", "0.5", "midpoint"]

    def test_a_changed_duration_is_rejected(self, monkeypatch, paths):
        fake_program(monkeypatch, lambda args: sf.write(args[4], np.zeros(44100 * 3, np.float32), 44100))
        with pytest.raises(ValueError, match="duration"):
            ResembleEnhance(**paths)(tone(2, -20), RATE)

    def test_default_interpreter_is_found_on_path(self, monkeypatch, paths, tmp_path):
        monkeypatch.setenv("PATH", str(tmp_path))
        monkeypatch.chdir(paths["run_dir"])

        def make(args):
            samples, rate = sf.read(args[3], dtype="float32")
            sf.write(args[4], samples, rate)

        calls = fake_program(monkeypatch, make)
        ResembleEnhance(run_dir=paths["run_dir"])(tone(2, -20), RATE)
        assert calls[0][0] == paths["python"]

    def test_a_missing_interpreter_is_named(self, paths):
        with pytest.raises(FileNotFoundError, match="Python"):
            ResembleEnhance(python="/nope/python", run_dir=paths["run_dir"])(tone(1, -20), RATE)

    def test_a_failing_worker_reports_its_stderr(self, monkeypatch, paths):
        monkeypatch.setattr(enhance.subprocess, "run",
                            lambda args, **k: subprocess.CompletedProcess(args, 1, "", "CUDA out of memory"))
        with pytest.raises(RuntimeError, match="CUDA out of memory"):
            ResembleEnhance(**paths)(tone(1, -20), RATE)


class TestDeepFilter:
    def test_a_dropped_final_frame_is_restored_from_the_input(self, monkeypatch, tmp_path):
        binary = tmp_path / f"deep-filter{EXECUTABLE_SUFFIX}"
        binary.touch()
        binary.chmod(0o755)
        monkeypatch.setenv("PATH", str(tmp_path))
        work_dir = tmp_path / "work"
        work_dir.mkdir()
        monkeypatch.chdir(work_dir)

        def make(args):
            if args[0] == "ffmpeg":
                source, target = args[args.index("-i") + 1], args[-1]
                samples, rate = sf.read(source, dtype="float32")
                wanted = int(args[args.index("-ar") + 1])
                import librosa
                sf.write(target, librosa.resample(samples, orig_sr=rate, target_sr=wanted), wanted)
            else:
                out_dir, source = args[-2], args[-1]
                samples, rate = sf.read(source, dtype="float32")
                sf.write(f"{out_dir}/narration.wav", samples[:-480] * .5, rate)
        calls = fake_program(monkeypatch, make)
        audio = tone(1, -20)
        out, report = DeepFilter(attenuation_db=6)(audio, RATE)
        assert calls[1][0] == str(binary)
        assert len(out) == len(audio) and report == dict(attenuation_db=6)
        assert np.allclose(out[-50:], audio[-50:], atol=1e-3)


class TestQuality:
    def test_listen_spans_merge_overlapping_low_windows(self):
        scores = [(0.0, 4.5), (.5, 3.5), (1.0, 3.2), (4.0, 3.0), (6.0, 4.4)]
        assert quality.listen_spans(scores, threshold=3.89) == [(.5, 3.0, 3.2), (4.0, 6.0, 3.0)]

    def test_take_score_is_the_mean_of_the_worst_windows(self):
        scores = [(i * .5, s) for i, s in enumerate([4.0, 4.0, 4.0, 4.0, 2.0])]
        assert quality.take_score(scores) == 2.0
        assert quality.take_score([]) is None

    def test_mostly_pause_windows_are_not_scored(self, monkeypatch):
        import torch

        class Model:
            def __call__(self, window, rate):
                return torch.tensor(3.0)
        monkeypatch.setattr(quality, "_load", lambda: Model())
        audio = np.concatenate([tone(3, -20), np.zeros(RATE * 4, np.float32)])
        windows = quality.window_scores(audio, RATE)
        assert windows and max(t for t, _ in windows) < 3.0

    @pytest.mark.parametrize("speech_seconds", [0, .25])
    def test_silence_does_not_load_the_model(self, monkeypatch, speech_seconds):
        def unexpected_load():
            pytest.fail("No window has enough speech for scoring")

        monkeypatch.setattr(quality, "_load", unexpected_load)
        audio = np.concatenate((tone(speech_seconds, -20), np.zeros(8 * RATE, dtype=np.float32)))
        assert quality.window_scores(audio, RATE) == []

    @pytest.mark.parametrize("tail", [0, .001, .49])
    def test_last_window_covers_the_tail(self, monkeypatch, tail):
        monkeypatch.setattr(quality, "_load", lambda: lambda wave, rate: 3.0)
        audio = np.full(round((2 + tail) * quality.RATE), .1, dtype=np.float32)
        expected_starts = [0.0, tail] if tail else [0.0]
        scores = quality.window_scores(audio, quality.RATE)
        assert [start for start, _ in scores] == expected_starts

    def test_score_file_invalidates_sidecar_after_a_same_size_rewrite(self, monkeypatch, tmp_path):
        path = tmp_path / "take.wav"
        calls = []

        def score(samples, rate):
            calls.append(samples)
            return [(0.0, 2.0 if samples[0] < .2 else 4.0)]

        monkeypatch.setattr(quality, "window_scores", score)
        sf.write(path, np.full(RATE, .125), RATE)
        original = quality.score_file(path)
        assert original["score"] == 2.0
        assert quality.score_file(path) == original and len(calls) == 1
        sf.write(path, np.full(RATE, .25), RATE)
        revised = quality.score_file(path)
        assert revised["score"] == 4.0
        assert quality.score_file(path) == revised and len(calls) == 2
