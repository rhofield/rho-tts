import hashlib

import pytest

from rho_tts.finetuning.storage import read, write
from rho_tts.ui.pilot_review import decisions, pilots, save, take


def test_review_reopens_flagged_clip_and_preserves_qc(tmp_path):
    folder = tmp_path / "voice/pilot"
    folder.mkdir(parents=True)
    write(folder / "source.json", {})
    write(folder / "summary.json", [{"clip": "take.wav"}])
    audio = b"test audio"
    sha = hashlib.sha256(audio).hexdigest()
    (folder / "take.wav").write_bytes(audio)
    evidence = {"eligible": False, "audio_sha256": sha}
    write(folder / "take.json", evidence)
    assert pilots(tmp_path) == ["voice/pilot"]
    assert take(folder, "take.wav") == (evidence, audio)
    save(folder, "take.wav", sha, "Sounds right", "ASR missed a word")
    assert decisions(folder)["take.wav"]["automated_pass"] is False
    assert read(folder / "take.json") == evidence
    save(folder, "take.wav", sha, "Needs another take", "Delivery drifted")
    assert decisions(folder)["take.wav"]["note"] == "Delivery drifted"
    (folder / "take.wav").write_bytes(b"changed")
    with pytest.raises(ValueError, match="changed"):
        save(folder, "take.wav", sha, "Sounds right", "")
