import re
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np


def save_wav(audio: np.ndarray, sample_rate: int, path: Path) -> None:
    """Save a float32 mono numpy array as a 16-bit PCM WAV file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    audio_int16 = (np.clip(audio, -1.0, 1.0) * 32767).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(audio_int16.tobytes())


def _resample_linear(audio: np.ndarray, src_rate: int, dst_rate: int) -> np.ndarray:
    """Resample a 1-D float array via linear interpolation. Adequate for speech
    fed to Whisper/pyannote, and avoids a hard dependency on scipy/librosa."""
    if src_rate == dst_rate or audio.size == 0:
        return audio
    duration = audio.shape[0] / float(src_rate)
    dst_len = int(round(duration * dst_rate))
    if dst_len <= 0:
        return np.zeros(0, dtype=np.float32)
    src_idx = np.linspace(0.0, audio.shape[0] - 1, num=dst_len, dtype=np.float64)
    resampled = np.interp(src_idx, np.arange(audio.shape[0]), audio)
    return resampled.astype(np.float32)


def load_wav(path: Path, target_sample_rate: int) -> np.ndarray:
    """
    Load an audio file as a float32 mono array at target_sample_rate, matching
    the format the live recorder produces (so it can flow through the same
    diarize → transcribe pipeline).

    Uses soundfile when available (handles WAV/FLAC/OGG and float/int encodings);
    falls back to the stdlib `wave` reader for 16-bit PCM WAV. Formats libsndfile
    cannot open (Zoom's .m4a/AAC, for one) are decoded with PyAV through
    faster-whisper's decode_audio(). Multi-channel audio is down-mixed to mono and
    the signal is resampled if its rate differs.
    """
    audio: Optional[np.ndarray] = None
    src_rate: Optional[int] = None

    try:
        import soundfile as sf
        try:
            data, src_rate = sf.read(str(path), dtype="float32", always_2d=True)
        except RuntimeError:  # sf.LibsndfileError: format not recognized
            return _decode_with_av(path, target_sample_rate)
        audio = data.mean(axis=1)  # down-mix to mono
    except ImportError:
        if path.suffix.lower() != ".wav":
            return _decode_with_av(path, target_sample_rate)
        with wave.open(str(path), "rb") as wf:
            src_rate = wf.getframerate()
            n_channels = wf.getnchannels()
            sampwidth = wf.getsampwidth()
            frames = wf.readframes(wf.getnframes())
        if sampwidth != 2:
            raise ValueError(
                f"Unsupported WAV sample width ({sampwidth * 8}-bit) in {path.name}; "
                "install the 'soundfile' package to read non-16-bit audio."
            )
        ints = np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0
        if n_channels > 1:
            ints = ints.reshape(-1, n_channels).mean(axis=1)
        audio = ints

    if audio is None or src_rate is None:
        raise ValueError(f"Could not read audio from {path}.")

    audio = np.ascontiguousarray(audio, dtype=np.float32)
    return _resample_linear(audio, src_rate, target_sample_rate)


def _decode_with_av(path: Path, target_sample_rate: int) -> np.ndarray:
    """Decode any container/codec FFmpeg knows (m4a, aac, mp4, ...) to mono float32
    at target_sample_rate. PyAV ships with faster-whisper, so this adds no
    dependency."""
    from faster_whisper import decode_audio
    audio = decode_audio(str(path), sampling_rate=target_sample_rate)
    return np.ascontiguousarray(audio, dtype=np.float32)


def read_text(path: Path) -> str:
    """Read a UTF-8 text file. Returns empty string if file does not exist."""
    try:
        return path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return ""
    except Exception as e:
        return f"[Error reading file: {e}]"


def write_text(path: Path, content: str) -> None:
    """Write content to a UTF-8 file, creating parent directories as needed."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")


def append_text(path: Path, content: str) -> None:
    """Append content to a UTF-8 file, creating it if it doesn't exist."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(content)


# ---------------------------------------------------------------------------
# Section parsing
# ---------------------------------------------------------------------------

# Matches top-level lettered sections: ## A. Title, ## B. Title, etc.
_SECTION_PATTERN = re.compile(r"^## ([A-F])\.", re.MULTILINE)


def parse_summary_sections(summary_text: str) -> dict[str, str]:
    """
    Parse a summary markdown file into its named sections.

    Returns a dict with keys:
        'header'     - everything before ## A.
        'overview'   - ## A. section
        'action_items'  - ## B. section
        'unresolved'    - ## C. section
        'projects'      - ## D. section
        'ai_analysis'   - ## E. section
        'questions'     - ## F. section (may be absent)
        'raw'           - original full text
    """
    labels = {
        "A": "overview",
        "B": "action_items",
        "C": "unresolved",
        "D": "projects",
        "E": "ai_analysis",
        "F": "questions",
    }

    sections: dict[str, str] = {"raw": summary_text}

    # Find all section boundaries
    matches = list(_SECTION_PATTERN.finditer(summary_text))

    if not matches:
        sections["header"] = summary_text
        for key in labels.values():
            sections[key] = ""
        return sections

    # Everything before the first section is the header
    sections["header"] = summary_text[: matches[0].start()]

    for i, match in enumerate(matches):
        letter = match.group(1)
        key = labels.get(letter, f"section_{letter}")
        start = match.start()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(summary_text)
        sections[key] = summary_text[start:end].strip()

    # Ensure all keys exist
    for key in labels.values():
        sections.setdefault(key, "")

    return sections


def extract_unresolved_action_items(summary_text: str) -> str:
    """
    Extract section C (Unresolved Action Items) from a summary file.
    Returns the raw markdown text of that section, or empty string.
    """
    sections = parse_summary_sections(summary_text)
    return sections.get("unresolved", "")


def extract_action_items_this_meeting(summary_text: str) -> str:
    """
    Extract section B (Action Items from this meeting) from a summary file.
    These become candidates for 'unresolved' in the next meeting.
    """
    sections = parse_summary_sections(summary_text)
    return sections.get("action_items", "")


# Matches a single action-item checkbox line; captures the text after the box.
_ACTION_ITEM_LINE_RE = re.compile(r"^\s*-\s*\[[ xX]\]\s*(.+?)\s*$", re.MULTILINE)
# Matches a ### project/topic sub-header within section B.
_SUBHEADER_RE = re.compile(r"^###\s+(.+?)\s*$")
# Matches an item that begins with an ID token, e.g. `2026-05-12b.3`.
_ITEM_ID_RE = re.compile(r"^`(\d{4}-\d{2}-\d{2}[a-z]?\.\d+)`\s*(.*)$")


@dataclass
class ActionItem:
    item_id: Optional[str]  # e.g. "2026-05-12b.3"; None for pre-ID summaries
    text: str               # task text, markdown intact, no checkbox or ID token


@dataclass
class ActionItemGroup:
    header: str
    items: list[ActionItem]


def extract_carried_action_items(summary_text: str) -> list[ActionItemGroup]:
    """
    Extract action items from sections B and C of a summary, grouped for the
    pre-meeting checklist.

    Section B items keep their ### project/topic sub-headers; section C items
    are collected under a single "Carried Forward" group. Each item's ID token
    (`YYYY-MM-DD.N`) is parsed out when present — older summaries have none.
    Items are de-duplicated across both sections.
    """
    sections = parse_summary_sections(summary_text)
    groups: list[ActionItemGroup] = []
    seen: set[str] = set()

    def add_item(group: ActionItemGroup, raw: str) -> None:
        m = _ITEM_ID_RE.match(raw)
        item_id, text = (m.group(1), m.group(2).strip()) if m else (None, raw)
        key = item_id or text
        if key in seen:
            return
        seen.add(key)
        group.items.append(ActionItem(item_id=item_id, text=text))

    # Section B — preserve ### sub-headers as group headers.
    current: Optional[ActionItemGroup] = None
    for line in sections.get("action_items", "").splitlines():
        sub = _SUBHEADER_RE.match(line.strip())
        if sub:
            current = ActionItemGroup(header=sub.group(1), items=[])
            groups.append(current)
            continue
        item = _ACTION_ITEM_LINE_RE.match(line)
        if item:
            if current is None:
                current = ActionItemGroup(header="From Last Meeting", items=[])
                groups.append(current)
            add_item(current, item.group(1).strip())

    # Section C — one flat "Carried Forward" group.
    carried = ActionItemGroup(header="Carried Forward", items=[])
    for item in _ACTION_ITEM_LINE_RE.finditer(sections.get("unresolved", "")):
        add_item(carried, item.group(1).strip())
    if carried.items:
        groups.append(carried)

    return [g for g in groups if g.items]


def build_pre_meeting_brief(summary_text: str, notes_text: str = "") -> str:
    """
    Construct the pre-meeting brief shown before starting a meeting.

    Combines:
      - Unresolved action items from last summary (section C)
      - Action items from last meeting (section B) — in case some were resolved
        but we want the advisor to verify
      - Any freeform notes added between meetings
    """
    parts = []

    unresolved = extract_unresolved_action_items(summary_text)
    if unresolved:
        parts.append("### Unresolved Items (Carried Forward)\n")
        # Strip the section header line, keep the content
        body = re.sub(r"^## C\.[^\n]*\n", "", unresolved).strip()
        parts.append(body)

    action_items = extract_action_items_this_meeting(summary_text)
    if action_items:
        parts.append("\n\n### Action Items from Last Meeting\n")
        body = re.sub(r"^## B\.[^\n]*\n", "", action_items).strip()
        parts.append(body)

    if notes_text.strip():
        parts.append("\n\n### Notes Added Since Last Meeting\n")
        parts.append(notes_text.strip())

    if not parts:
        return "(No previous meeting data. This appears to be the first meeting.)"

    return "".join(parts)
