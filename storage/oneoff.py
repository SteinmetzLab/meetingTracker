"""
One-off meetings: meetings that are not a recurring 1:1 with a trainee (a
collaborator call, a committee meeting, a planning session with several people).

Each meeting gets its own folder under `config.oneoff_dir`, e.g.

    oneoff_meetings/2026-09-23_1430_Grant_planning/
        meeting.json                                   details as entered
        2026-09-23_Grant_planning_Summary.md
        2026-09-23_Grant_planning_Transcript_Diarized.md   (if transcripts kept)

`OneOffMeeting` exposes the same `name` / `*_path(date_str)` interface as
`storage.trainee.Trainee`, so `processing.pipeline.build_transcript_for_summary()`
can write its transcript for either without knowing which it has.
"""
import json
import re
from dataclasses import asdict, dataclass, field
from dataclasses import fields as dataclasses_fields
from datetime import datetime
from pathlib import Path
from typing import Optional

# Deliberately loose: this catches typos like a missing "@" or a stray name in the
# email box, not every RFC 5322 edge case.
_EMAIL_RE = re.compile(r"^[^@\s,;<>]+@[^@\s,;<>]+\.[^@\s,;<>]+$")


def default_meeting_name(when: datetime) -> str:
    return f"Meeting {when:%Y-%m-%d %H:%M}"


def split_list(text: str) -> list[str]:
    """Split a comma/semicolon/newline separated field, dropping blanks."""
    return [p.strip() for p in re.split(r"[,;\n]", text or "") if p.strip()]


def parse_emails(text: str) -> tuple[list[str], list[str]]:
    """(valid, invalid) addresses from a comma/semicolon/whitespace separated field.
    Accepts "Name <addr@x.org>" and keeps just the address."""
    valid, invalid = [], []
    for token in re.split(r"[,;\n]", text or ""):
        token = token.strip()
        if not token:
            continue
        m = re.search(r"<([^>]+)>", token)
        addr = (m.group(1) if m else token).strip()
        (valid if _EMAIL_RE.match(addr) else invalid).append(addr if m else token)
    # De-duplicate, case-insensitively, preserving order.
    seen, unique = set(), []
    for addr in valid:
        if addr.lower() not in seen:
            seen.add(addr.lower())
            unique.append(addr)
    return unique, invalid


def _slug(text: str) -> str:
    safe = re.sub(r"[^\w\s\-]", "", text).strip()
    safe = re.sub(r"\s+", "_", safe)
    return safe[:60].strip("_") or "Meeting"


@dataclass
class OneOffDetails:
    """What the details dialog edits. Plain data; safe to copy and compare."""

    name: str
    date: str                          # ISO date, YYYY-MM-DD
    started_at: str                    # ISO datetime the meeting screen opened
    default_name: str = ""             # the pre-filled name, to spot "unchanged"
    attendees: list[str] = field(default_factory=list)
    emails: list[str] = field(default_factory=list)
    num_speakers: Optional[int] = None  # None = let pyannote estimate
    context_files: list[str] = field(default_factory=list)
    notes: str = ""
    send_transcript: bool = True
    # False = transcript only: no Claude call, no email. The transcript is kept in
    # the meeting folder (and, for an imported file, copied next to it).
    generate_summary: bool = True

    @classmethod
    def new(cls, when: Optional[datetime] = None) -> "OneOffDetails":
        when = when or datetime.now()
        name = default_meeting_name(when)
        return cls(
            name=name, date=when.date().isoformat(),
            started_at=when.isoformat(timespec="seconds"), default_name=name,
        )


@dataclass
class OneOffMeeting:
    details: OneOffDetails
    folder: Path

    @property
    def name(self) -> str:
        return self.details.name

    @property
    def _file_stem(self) -> str:
        # An untouched default name ("Meeting 2026-09-23 14:30") would repeat the
        # date that already prefixes every file name.
        if self.details.name == self.details.default_name:
            return "Meeting"
        return _slug(self.details.name)

    def transcript_path(self, date_str: str) -> Path:
        return self.folder / f"{date_str}_{self._file_stem}_Transcript.md"

    def diarized_transcript_path(self, date_str: str) -> Path:
        return self.folder / f"{date_str}_{self._file_stem}_Transcript_Diarized.md"

    def summary_path(self, date_str: str) -> Path:
        return self.folder / f"{date_str}_{self._file_stem}_Summary.md"

    @property
    def metadata_path(self) -> Path:
        return self.folder / "meeting.json"

    def write_metadata(self) -> None:
        self.folder.mkdir(parents=True, exist_ok=True)
        self.metadata_path.write_text(
            json.dumps(asdict(self.details), indent=2), encoding="utf-8"
        )


def create_oneoff_meeting(root: Path, details: OneOffDetails) -> OneOffMeeting:
    """
    Create (and so reserve) a fresh folder for this meeting and write its
    meeting.json. The folder is made immediately, on the main thread, so two
    one-off meetings finalized in the same minute can never share one.
    """
    try:
        started = datetime.fromisoformat(details.started_at)
        stamp = f"{details.date}_{started:%H%M}"
    except ValueError:
        stamp = details.date
    probe = OneOffMeeting(details=details, folder=root)
    base = f"{stamp}_{probe._file_stem}"

    root.mkdir(parents=True, exist_ok=True)
    for suffix in [""] + [f"_{c}" for c in "bcdefghijklmnopqrstuvwxyz"]:
        folder = root / f"{base}{suffix}"
        try:
            folder.mkdir()
        except FileExistsError:
            continue
        meeting = OneOffMeeting(details=details, folder=folder)
        meeting.write_metadata()
        return meeting
    raise RuntimeError(f"Could not create a folder for '{base}' under {root}.")


def load_oneoff_meeting(folder: Path) -> OneOffMeeting:
    """Rebuild a meeting from its folder. A missing or corrupt meeting.json (a
    crash between mkdir and write, a hand edit) degrades to details taken from
    the folder name instead of hiding the meeting."""
    try:
        data = json.loads((folder / "meeting.json").read_text(encoding="utf-8"))
        known = {f.name for f in dataclasses_fields(OneOffDetails)}
        details = OneOffDetails(**{k: v for k, v in data.items() if k in known})
    except Exception:
        m = re.match(r"(\d{4}-\d{2}-\d{2})(?:_(\d{2})(\d{2}))?_?(.*)", folder.name)
        day = m.group(1) if m else ""
        started = f"{day}T{m.group(2)}:{m.group(3)}:00" if m and m.group(2) else day
        name = (m.group(4) if m else folder.name).replace("_", " ") or folder.name
        details = OneOffDetails(name=name, date=day, started_at=started)
    return OneOffMeeting(details=details, folder=folder)


def list_oneoff_meetings(root: Path) -> list[OneOffMeeting]:
    """Every meeting folder under `root`, newest first (folder names start with
    date and time, so name order is chronological)."""
    if not root.exists():
        return []
    folders = sorted((p for p in root.iterdir() if p.is_dir()), key=lambda p: p.name, reverse=True)
    return [load_oneoff_meeting(f) for f in folders]


def _first(folder: Path, pattern: str) -> Optional[Path]:
    hits = sorted(folder.glob(pattern))
    return hits[0] if hits else None


def find_summary(meeting: OneOffMeeting) -> Optional[Path]:
    # Globbed rather than rebuilt from the name, so a meeting still shows its
    # files if they were named under an older convention or renamed by hand.
    return _first(meeting.folder, "*_Summary.md")


def find_transcript(meeting: OneOffMeeting) -> Optional[Path]:
    """The diarized transcript if there is one, else the plain fallback one."""
    return _first(meeting.folder, "*_Transcript_Diarized.md") or _first(meeting.folder, "*_Transcript.md")
