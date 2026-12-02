import re
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Optional


class TraineeExistsError(Exception):
    pass


BLANK_PROFILE_TEMPLATE = """\
# Trainee Profile: {name}

## Personal Information
- **Full Name**: {name}
- **Email**:
- **Year in Program**:
- **Start Date**:
- **Program**:
- **Advisor**:

## Research Focus
[2–3 sentence description of their primary research area.]

## Funding
- **Current**:
- **Previous**:

## Projects
### Project 1: [Title]
[Brief description.]

## Background & Skills
- **Techniques**:
- **Languages**:
- **Prior Education**:

## Notes
[Freeform persistent notes — learning style, context, anything useful to remember.]
"""


@dataclass
class Trainee:
    name: str          # Display name, e.g. "Anna Kowalski"
    folder: Path       # Absolute path to this trainee's folder

    @property
    def profile_path(self) -> Path:
        return self.folder / "profile.md"

    @property
    def _retired_marker_path(self) -> Path:
        return self.folder / ".retired"

    @property
    def is_retired(self) -> bool:
        """A retired trainee stays in the list and can still hold meetings, but
        is greyed/sorted to the bottom and excluded from the weekly outlook."""
        return self._retired_marker_path.exists()

    def set_retired(self, retired: bool) -> None:
        if retired:
            self._retired_marker_path.write_text("", encoding="utf-8")
        else:
            self._retired_marker_path.unlink(missing_ok=True)

    def email(self) -> Optional[str]:
        """Extract email address from profile.md. Returns None if not set."""
        try:
            content = self.profile_path.read_text(encoding="utf-8")
            m = re.search(r"\*\*Email\*\*:\s*(\S+@\S+)", content)
            if m:
                return m.group(1).strip()
        except Exception:
            pass
        return None

    def summary_files(self) -> list[Path]:
        """Return list of summary .md files, sorted newest-first (lexicographic on filename)."""
        files = sorted(
            self.folder.glob("*_Summary.md"),
            key=lambda p: p.name,
            reverse=True,
        )
        return files

    def latest_summary(self) -> Optional[Path]:
        files = self.summary_files()
        return files[0] if files else None

    def _safe_name(self) -> str:
        """Name safe for use in filenames (spaces → underscores)."""
        return self.name.replace(" ", "_")

    def transcript_path(self, date_str: str) -> Path:
        return self.folder / f"{date_str}_{self._safe_name()}_Transcript_Live.md"

    def diarized_transcript_path(self, date_str: str) -> Path:
        return self.folder / f"{date_str}_{self._safe_name()}_Transcript_Diarized.md"

    def summary_path(self, date_str: str) -> Path:
        return self.folder / f"{date_str}_{self._safe_name()}_Summary.md"

    def next_meeting_date_str(
        self,
        base: Optional[str] = None,
        exclude: Optional[set[str]] = None,
    ) -> str:
        """
        Pick a date string for a new meeting. Defaults to today's ISO date,
        with a letter suffix (b, c, ...) appended if any related file for that
        date already exists. Avoids overwriting on a same-day second meeting.

        Pass `base` (an ISO date like "2026-06-05") to anchor on a different
        day — used when processing a recording from an earlier meeting.

        Pass `exclude` to also skip strings that no file uses yet but that an
        in-flight job has already claimed — see
        MeetingTrackerApp.reserve_meeting_date_str().
        """
        base = base or date.today().isoformat()
        exclude = exclude or set()
        suffixes = [""] + [chr(ord("b") + i) for i in range(25)]  # "", "b", ..., "z"
        for suffix in suffixes:
            candidate = base + suffix
            if candidate in exclude:
                continue
            if not (
                self.transcript_path(candidate).exists()
                or self.diarized_transcript_path(candidate).exists()
                or self.summary_path(candidate).exists()
            ):
                return candidate
        return base  # fall back; will overwrite


def _folder_name(name: str) -> str:
    """Convert display name to a safe folder name."""
    # Keep letters, digits, spaces (→ underscores), hyphens
    safe = re.sub(r"[^\w\s\-]", "", name).strip()
    safe = re.sub(r"\s+", "_", safe)
    return safe


def list_trainees(trainees_dir: Path) -> list["Trainee"]:
    """Scan trainees_dir for subdirectories; return Trainee list sorted by name."""
    if not trainees_dir.exists():
        return []
    trainees = []
    for entry in sorted(trainees_dir.iterdir()):
        if entry.is_dir():
            # Try to read display name from profile.md header
            profile = entry / "profile.md"
            display_name = entry.name.replace("_", " ")
            if profile.exists():
                try:
                    first_line = profile.read_text(encoding="utf-8").splitlines()[0]
                    if first_line.startswith("# Trainee Profile:"):
                        display_name = first_line[len("# Trainee Profile:"):].strip()
                except Exception:
                    pass
            trainees.append(Trainee(name=display_name, folder=entry))
    # Active trainees first (alphabetical), retired ones last (alphabetical).
    trainees.sort(key=lambda t: (t.is_retired, t.name.lower()))
    return trainees


def create_trainee(trainees_dir: Path, name: str) -> "Trainee":
    """
    Create a new trainee folder with a blank profile.md.
    Raises TraineeExistsError if the folder already exists.
    """
    name = name.strip()
    if not name:
        raise ValueError("Trainee name cannot be empty.")

    folder_name = _folder_name(name)
    folder = trainees_dir / folder_name

    if folder.exists():
        raise TraineeExistsError(f"A trainee folder already exists for '{name}'.")

    trainees_dir.mkdir(parents=True, exist_ok=True)
    folder.mkdir(parents=True)

    profile_content = BLANK_PROFILE_TEMPLATE.format(name=name)
    (folder / "profile.md").write_text(profile_content, encoding="utf-8")

    return Trainee(name=name, folder=folder)
