"""
Build a synthetic multi-speaker "meeting" with macOS `say`, with known ground truth.

Used to validate diarization + transcription end to end on the Mac without a real
recording. Voices are synthetic, so this checks the plumbing and gross accuracy,
not real-room performance. Writes <out>.wav (mono 16 kHz) and <out>.json (turns).

    python tests/make_synthetic_meeting.py /path/to/out
"""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from storage.file_io import load_wav, save_wav  # noqa: E402

SR = 16000
VOICES = {"Nick": "Daniel", "Maria": "Samantha", "Tom": "Fred"}
SCRIPT = [
    ("Nick", "Hi Maria, hi Tom. Thanks for joining. Today I want to plan the widefield imaging experiments for the grant."),
    ("Maria", "Thanks Nick. I brought the draft of aim two. We need about twelve mice per group for the chemogenetic silencing."),
    ("Tom", "I can build the second rig by the end of October if the cameras arrive. The PCO Edge is back ordered."),
    ("Nick", "Okay. Maria, can you send the power analysis to Tom by Friday? Tom, please price out an alternative camera."),
    ("Maria", "Yes, I will send the power analysis by Friday. Should we use DCZ at point one milligrams per kilogram?"),
    ("Tom", "The last cohort used point one and it worked well. I would keep it."),
    ("Nick", "Agreed, we will keep the dose at point one. Hello Claude, what is a typical frame rate for widefield calcium imaging? Thank you Claude."),
    ("Maria", "I think we usually run at thirty five hertz with alternating blue and violet illumination."),
    ("Nick", "Great. Let's meet again in two weeks. Thanks everyone."),
]


def main(out: Path) -> None:
    pieces, turns, t = [], [], 0.0
    gap = np.zeros(int(0.6 * SR), dtype=np.float32)
    with tempfile.TemporaryDirectory() as td:
        for i, (who, text) in enumerate(SCRIPT):
            aiff = Path(td) / f"{i}.wav"
            subprocess.run(
                ["say", "-v", VOICES[who], "-o", str(aiff), "--data-format=LEI16@16000", text],
                check=True,
            )
            audio = load_wav(aiff, SR)
            turns.append({"speaker": who, "start": t, "end": t + len(audio) / SR, "text": text})
            pieces += [audio, gap]
            t += (len(audio) + len(gap)) / SR
    full = np.concatenate(pieces)
    save_wav(full, SR, out.with_suffix(".wav"))
    out.with_suffix(".json").write_text(json.dumps(turns, indent=2))
    print(f"{out.with_suffix('.wav')}: {len(full) / SR:.1f} s, {len(turns)} turns")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
