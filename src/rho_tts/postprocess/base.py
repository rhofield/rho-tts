"""The post-processing step interface, the chain that runs steps in order, and the step registry."""

from __future__ import annotations

import dataclasses
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Callable, ClassVar

import numpy as np

STEPS: dict[str, type[Step]] = {}


def register(cls):
    """Class decorator: make a :class:`Step` buildable from config by its ``name``."""
    if cls.name in STEPS and STEPS[cls.name] is not cls:
        raise ValueError(f"A post-processing step named '{cls.name}' is already registered")
    STEPS[cls.name] = cls
    return cls


def local(**kwargs):
    """A dataclass field left out of :meth:`Step.identity`: where something lives, not what it does.

    For example the path of an executable or of model weights. Moving them
    must not change a cache key, while changing a strength must.
    """
    return dataclasses.field(metadata={"identity": False}, **kwargs)


@dataclasses.dataclass
class Step:
    """One transform of mono float32 audio. Subclasses are dataclasses whose fields are the parameters.

    ``version`` names the algorithm. Bump it whenever the same parameters
    would produce different audio, so callers caching on :meth:`identity`
    regenerate.
    """

    name: ClassVar[str]
    version: ClassVar[str]

    def identity(self) -> dict:
        """``{step, version, **parameters}`` without :func:`local` fields; stable across machines."""
        params = {f.name: getattr(self, f.name) for f in dataclasses.fields(self)
                  if f.metadata.get("identity", True)}
        return dict(step=self.name, version=self.version, **params)

    def apply(self, samples: np.ndarray, rate: int) -> tuple[np.ndarray, dict]:
        """``(processed samples, report)``. Must not change ``rate``; may change the length."""
        raise NotImplementedError

    def __call__(self, samples, rate):
        return self.apply(np.asarray(samples, dtype=np.float32), rate)


class Chain:
    """Steps applied in order. Empty is valid and returns the audio unchanged."""

    def __init__(self, steps: list[Step] | tuple[Step, ...] = ()):
        self.steps = list(steps)

    def identity(self) -> list[dict]:
        return [step.identity() for step in self.steps]

    def __bool__(self):
        return bool(self.steps)

    def __call__(self, samples, rate, *, cancel: Callable[[], None] | None = None):
        """``(samples, reports)``, one ``{step, report}`` per step. ``cancel`` runs between steps and may raise."""
        samples = np.asarray(samples, dtype=np.float32)
        if samples.ndim != 1:
            raise ValueError("Post-processing works on mono audio; mix it down first")
        reports = []
        for step in self.steps:
            if cancel:
                cancel()
            samples, report = step(samples, rate)
            reports.append(dict(step=step.name, report=report))
        return samples, reports

    def apply_file(self, source, destination, *, subtype="PCM_16", cancel=None):
        """Process ``source`` into ``destination``; channels are mixed down and restored. Returns the reports."""
        import soundfile as sf

        audio, rate = sf.read(source, dtype="float32", always_2d=True)
        processed, reports = self(audio.mean(axis=1), rate, cancel=cancel)
        out = np.repeat(processed[:, None], audio.shape[1], axis=1)
        destination = Path(destination)
        with TemporaryDirectory(dir=destination.parent) as staging_dir:
            staged = Path(staging_dir) / "audio.wav"
            sf.write(staged, out, rate, subtype=subtype)
            staged.replace(destination)
        return reports


def build_step(config: dict) -> Step:
    """A step from ``{"step": name, **parameters}``."""
    config = dict(config)
    name = config.pop("step", None)
    if name not in STEPS:
        raise ValueError(f"Unknown post-processing step {name!r}. Known: {', '.join(sorted(STEPS))}")
    cls = STEPS[name]
    known = {f.name for f in dataclasses.fields(cls)}
    unknown = sorted(set(config) - known)
    if unknown:
        raise ValueError(f"Unknown parameter(s) for '{name}': {', '.join(unknown)}. Known: {', '.join(sorted(known))}")
    return cls(**config)


def build_chain(configs) -> Chain:
    """A :class:`Chain` from a list of step configs (see :func:`build_step`)."""
    return Chain([build_step(c) for c in configs or ()])
