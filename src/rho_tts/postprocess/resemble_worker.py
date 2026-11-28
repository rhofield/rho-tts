"""Run Resemble Enhance on one file, under the enhancer's own Python, not the caller's.

Kept free of rho_tts imports: :class:`~rho_tts.postprocess.enhance.ResembleEnhance` starts it with that venv's
Python, which pins its own packages (torch 2.1, deepspeed).

    python resemble_worker.py SOURCE DESTINATION RUN_DIR LAMBD NFE [TAU SOLVER]
"""

import sys
from pathlib import Path


def main(source, destination, run_dir, lambd, nfe, tau=.5, solver='midpoint'):
    import soundfile as sf
    import torch
    from resemble_enhance.enhancer.inference import enhance

    wav, rate = sf.read(source, dtype='float32', always_2d=True)
    mono = torch.from_numpy(wav.mean(axis=1))
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    enhanced, enhanced_rate = enhance(mono, rate, device, nfe=int(nfe), solver=solver, lambd=float(lambd),
                                      tau=float(tau), run_dir=Path(run_dir))
    sf.write(destination, enhanced.cpu().numpy(), enhanced_rate, subtype='FLOAT')


if __name__ == '__main__':
    main(*sys.argv[1:8])
