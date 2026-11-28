"""Post-processing for generated speech: configurable steps run in order.

    from rho_tts.postprocess import build_chain

    chain = build_chain([
        {"step": "trim_pauses", "max_pause_s": 2.0},
        {"step": "phrase_level", "target_db": -27},
        {"step": "resemble_enhance", "python": "~/.rho_tts/enhance/bin/python",
         "run_dir": "~/.rho_tts/enhance/enhancer_stage2", "lambd": 0.5},
    ])
    audio, reports = chain(audio, rate)         # mono float32
    chain.apply_file("take.wav", "clean.wav")
    chain.identity()                            # cache-key material

Steps: ``trim_pauses`` (:class:`~.pauses.TrimPauses`), ``phrase_level``
(:class:`~.leveling.PhraseLevel`), ``deepfilter`` (:class:`~.enhance.DeepFilter`)
and ``resemble_enhance`` (:class:`~.enhance.ResembleEnhance`). Add one by
subclassing :class:`Step` as a dataclass and decorating it with :func:`register`.

:mod:`.quality` scores voice quality (UTMOS) for ranking takes; it is a
measure, not a step.

Needs the ``postprocess`` extra (soundfile, librosa).
"""

from .base import STEPS, Chain, Step, build_chain, build_step, local, register
from .enhance import DeepFilter, ResembleEnhance
from .leveling import PhraseLevel
from .pauses import TrimPauses

__all__ = ["STEPS", "Chain", "Step", "build_chain", "build_step", "local", "register",
           "DeepFilter", "ResembleEnhance", "PhraseLevel", "TrimPauses"]
