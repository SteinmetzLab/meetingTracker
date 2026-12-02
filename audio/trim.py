"""
Cropping a recording before it is processed.

Why this exists: it is easy to forget to click "End Meeting", so a recording can run
on for a long time after the meeting actually ended and pick up whatever was said in
the room afterwards. That extra audio is both a privacy problem and a waste of
processing time.

Pure automatic trimming can't solve it — what gets overheard is other *conversation*,
not silence, so there is no quiet tail to detect. What does work is that a meeting
ending is almost always followed by a pause before anything else happens. So this
module finds the long silences and offers them as candidate cut points, leaving the
actual choice to a human who knows roughly how long the meeting was.

Everything here is plain numpy on the mono float32 array the recorder produces.
"""
import logging

import numpy as np

logger = logging.getLogger(__name__)

# Frame size for the RMS envelope. Long enough to be cheap on a 90-minute
# recording, short enough to place a cut within a second or so.
_FRAME_SECONDS = 0.25

# A gap must be at least this long to be offered. Conversational pauses run to a
# few seconds; a meeting actually ending leaves far more.
DEFAULT_MIN_GAP_SECONDS = 90.0

# Silence threshold as a fraction of the recording's typical speech level. Relative
# rather than absolute so it works across microphones and gain settings.
_SILENCE_FRACTION = 0.08

# Absolute floor, so a recording of near-total silence isn't split into nonsense.
_ABSOLUTE_FLOOR = 1e-4


def frame_rms(audio: np.ndarray, sample_rate: int) -> np.ndarray:
    """RMS envelope of the audio, one value per _FRAME_SECONDS."""
    frame = max(1, int(_FRAME_SECONDS * sample_rate))
    usable = (len(audio) // frame) * frame
    if usable == 0:
        return np.zeros(0, dtype=np.float32)
    frames = audio[:usable].reshape(-1, frame).astype(np.float32)
    return np.sqrt(np.mean(frames * frames, axis=1))


def find_silence_gaps(
    audio: np.ndarray,
    sample_rate: int,
    min_gap_seconds: float = DEFAULT_MIN_GAP_SECONDS,
) -> list[tuple[float, float]]:
    """
    Locate stretches of near-silence at least `min_gap_seconds` long.

    Returns [(start_seconds, end_seconds), ...] in time order. The threshold is
    derived from the 75th percentile of the frame envelope — a robust stand-in for
    "how loud is speech in this recording" that isn't thrown off by either a long
    quiet tail or a few loud bangs.
    """
    rms = frame_rms(audio, sample_rate)
    if rms.size == 0:
        return []

    speech_level = float(np.percentile(rms, 75))
    threshold = max(_ABSOLUTE_FLOOR, speech_level * _SILENCE_FRACTION)
    quiet = rms < threshold

    min_frames = max(1, int(round(min_gap_seconds / _FRAME_SECONDS)))
    gaps: list[tuple[float, float]] = []
    run_start = None

    for i, is_quiet in enumerate(quiet):
        if is_quiet and run_start is None:
            run_start = i
        elif not is_quiet and run_start is not None:
            if i - run_start >= min_frames:
                gaps.append((run_start * _FRAME_SECONDS, i * _FRAME_SECONDS))
            run_start = None
    if run_start is not None and len(quiet) - run_start >= min_frames:
        gaps.append((run_start * _FRAME_SECONDS, len(quiet) * _FRAME_SECONDS))

    logger.info(
        "Silence scan: %d gap(s) >= %.0fs (speech level %.4f, threshold %.4f).",
        len(gaps), min_gap_seconds, speech_level, threshold,
    )
    return gaps


def trim(audio: np.ndarray, sample_rate: int, keep_seconds: float) -> np.ndarray:
    """Return the first `keep_seconds` of audio (the whole thing if longer)."""
    keep = max(0, int(round(keep_seconds * sample_rate)))
    if keep >= len(audio):
        return audio
    logger.info(
        "Trimmed recording from %s to %s.",
        describe_duration(len(audio) / sample_rate),
        describe_duration(keep / sample_rate),
    )
    return audio[:keep]


def describe_duration(seconds: float) -> str:
    """Human-readable duration, e.g. "1h 34m" or "7m 12s"."""
    seconds = max(0, int(round(seconds)))
    hours, rem = divmod(seconds, 3600)
    minutes, secs = divmod(rem, 60)
    if hours:
        return f"{hours}h {minutes:02d}m"
    if minutes:
        return f"{minutes}m {secs:02d}s"
    return f"{secs}s"
