"""
Headless post-meeting pipeline, shared by two entry points:

- `gui/meeting_screen.py` — after a live recording ends.
- `gui/trainee_detail_screen.py` — "Process Recording", which runs an existing
  audio file (e.g. one rescued by killing the app mid-diarization, or recorded
  outside the app) through the same flow.

Two stages, kept separate so the summary stage can be retried after a transient
API failure without re-running the (expensive) diarization stage:

1. build_transcript_for_summary() — diarize → per-speaker re-transcribe, with a
   full-audio Whisper fallback. Writes the diarized transcript file.
2. generate_and_deliver_summary() — summary → speaker relabel → action-item IDs →
   write → email → cleanup.

All functions here are BLOCKING and must run on a background thread. Progress is
reported through an optional on_progress callback (see ProgressFn) so the caller
can marshal updates back to the main thread; `processing/meeting_job.py` wraps both
stages up as a background Job.
"""
import logging
import re
from pathlib import Path
from typing import Callable, Optional

import numpy as np

from ai.lab_knowledge import extract_lab_knowledge, write_lab_knowledge
from ai.summarizer import generate_oneoff_summary, generate_summary
from notifications.emailer import EmailError, send_email, send_summary_email
from processing import gpu_budget
from storage.context_docs import load_context
from storage.file_io import write_text
from storage.trainee import Trainee

logger = logging.getLogger(__name__)

# Progress reporter: (message, completed_steps=None, total_steps=None). The counts
# arrive only from stages that can actually count — the per-speaker-segment loop
# and the windowed full-audio fallback. Diarization and the Claude call are opaque
# and pass the message alone, which the job panel renders as an indeterminate bar.
ProgressFn = Callable[..., None]

# Matches: <!-- SPEAKER_ASSIGNMENT: Speaker 1=Prof, Speaker 2=Alice -->
_ASSIGNMENT_RE = re.compile(
    r"^<!--\s*SPEAKER_ASSIGNMENT:\s*(.+?)\s*-->\s*\n?", re.MULTILINE
)
# Matches a summary section header line, e.g. "## B. Action Items". Any capital
# letter, so a later section can never leave the ID pass stuck "inside" section B.
_SUMMARY_SECTION_RE = re.compile(r"^## ([A-Z])\.")
# Matches a checkbox line: group 1 = "- [ ] " prefix, group 2 = the rest.
_CHECKBOX_LINE_RE = re.compile(r"^(\s*-\s*\[[ xX]\]\s+)(.*)$")
# An item that already begins with an ID token.
_HAS_ID_RE = re.compile(r"^`\d{4}-\d{2}-\d{2}[a-z]?\.\d+`")


def _extract_speaker_assignment(summary_text: str) -> tuple[str, dict[str, str]]:
    """
    Strip the SPEAKER_ASSIGNMENT comment from the summary and return
    (cleaned_summary, {speaker_label: name}) mapping.
    Returns (original text, {}) if no comment found.
    """
    m = _ASSIGNMENT_RE.search(summary_text)
    if not m:
        return summary_text, {}
    pairs_str = m.group(1)
    mapping: dict[str, str] = {}
    for part in pairs_str.split(","):
        part = part.strip()
        if "=" in part:
            label, name = part.split("=", 1)
            mapping[label.strip()] = name.strip()
    cleaned = _ASSIGNMENT_RE.sub("", summary_text, count=1).lstrip("\n")
    return cleaned, mapping


def _apply_speaker_map(text: str, speaker_map: dict[str, str]) -> str:
    """Replace '[Speaker N]:' labels with real names."""
    for label, name in speaker_map.items():
        text = text.replace(f"[{label}]:", f"[{name}]:")
    return text


_LINE_RE = re.compile(r"^\[(Speaker \d+)\]:\s*(.*)$", re.MULTILINE)


def speaker_map_conflicts(transcript: str, speaker_map: dict[str, str]) -> list[str]:
    """
    Lines where a mapped speaker says their own assigned first name. People almost
    never do that except to introduce themselves, while saying someone ELSE's name
    ("Thanks, Nick") is constant; a mapping that trips this has most likely swapped
    speakers. Self-introductions ("I'm Nick", "this is Nick") are exempt.
    """
    conflicts = []
    by_label: dict[str, list[str]] = {}
    for label, text in _LINE_RE.findall(transcript or ""):
        by_label.setdefault(label, []).append(text)
    for label, name in speaker_map.items():
        first = (name.split() or [""])[0].strip(".,")
        if len(first) < 2 or first.lower() == "prof":
            continue
        word = re.escape(first)
        intro = re.compile(rf"\b(i'?m|i am|this is|my name is|it'?s)\s+{word}\b", re.IGNORECASE)
        for text in by_label.get(label, []):
            if re.search(rf"\b{word}\b", intro.sub("", text), re.IGNORECASE):
                conflicts.append(f"{label} (mapped to {name}) says \"{first}\": {text[:80]}")
    return conflicts


def _relabel_transcript(path: Path, speaker_map: dict[str, str]) -> None:
    """Rewrite a transcript file with real speaker names."""
    try:
        path.write_text(
            _apply_speaker_map(path.read_text(encoding="utf-8"), speaker_map),
            encoding="utf-8",
        )
        logger.info("Relabeled transcript: %s", path.name)
    except Exception:
        logger.exception("Failed to relabel transcript %s", path)


def _assign_action_item_ids(summary_text: str, meeting_date_str: str) -> str:
    """
    Inject `{meeting_date}.N` ID tokens into section B checkbox items.

    Section B holds this meeting's new action items, so each gets a fresh
    sequential ID. Section C items are carried verbatim by Claude and keep
    their original IDs, so they are left untouched.
    """
    lines = summary_text.split("\n")
    in_section_b = False
    n = 0
    for i, line in enumerate(lines):
        section = _SUMMARY_SECTION_RE.match(line)
        if section:
            in_section_b = section.group(1) == "B"
            continue
        if not in_section_b:
            continue
        m = _CHECKBOX_LINE_RE.match(line)
        if m and not _HAS_ID_RE.match(m.group(2)):
            n += 1
            lines[i] = f"{m.group(1)}`{meeting_date_str}.{n}` {m.group(2)}"
    return "\n".join(lines)


def build_transcript_for_summary(
    config,
    transcriber,
    diarizer,
    trainee: Trainee,
    audio: Optional[np.ndarray],
    meeting_date_str: str,
    num_speakers: int = 2,
    fallback_text: str = "",
    on_progress: Optional[ProgressFn] = None,
) -> str:
    """
    Diarize the audio and re-transcribe each speaker segment into a labeled
    transcript. If diarization is unavailable or yields nothing, fall back to a
    windowed Whisper pass over the full audio, and finally to `fallback_text`
    (e.g. a live-transcript snippet) if even that fails.

    Writes the diarized transcript to the trainee folder when diarization
    succeeds, or the plain fallback transcript when it does not. Returns the
    transcript string to feed to the summarizer.

    `trainee` may be a storage.trainee.Trainee or a storage.oneoff.OneOffMeeting;
    only `.name` and the `*_transcript_path(date_str)` builders are used.

    This is the machine's heaviest phase — an hour-plus of GPU work — so it runs
    inside the resource budget from processing/gpu_budget.py: below-normal process
    priority, capped CPU threads, serialized GPU access, and a VRAM cap.
    """
    gpu_budget.apply_cpu_limits(config)
    free_gib, total_gib = gpu_budget.vram_free_total_gib()
    if total_gib and free_gib < float(config.gpu_min_free_gib):
        msg = (
            f"Only {free_gib:.1f} GiB of {total_gib:.1f} GiB VRAM free — "
            "processing will be slower to keep the desktop responsive."
        )
        logger.warning(msg)
        if on_progress:
            on_progress(msg)

    try:
        with gpu_budget.low_priority(config):
            return _build_transcript(
                config, transcriber, diarizer, trainee, audio, meeting_date_str,
                num_speakers, fallback_text, on_progress,
            )
    finally:
        # Whisper deliberately stays resident: it takes ~a minute to load and the
        # app is long-lived, so paying that on every meeting is a bad trade for
        # ~1.5 GiB. What gets returned is torch's caching-allocator high-water
        # mark — measured at 746 MiB of reserved-but-unused VRAM after a
        # 10-minute diarization, and it scales with meeting length. That, not the
        # resident weights, is what starved the desktop.
        gpu_budget.release_torch_cache()
        gpu_budget.log_vram("processing complete")


def _build_transcript(
    config,
    transcriber,
    diarizer,
    trainee: Trainee,
    audio: Optional[np.ndarray],
    meeting_date_str: str,
    num_speakers: int,
    fallback_text: str,
    on_progress: Optional[ProgressFn],
) -> str:
    """Body of build_transcript_for_summary(), run inside the resource budget."""
    def progress(msg: str, done: Optional[int] = None, total: Optional[int] = None) -> None:
        if on_progress:
            on_progress(msg, done, total)

    transcript_for_summary = ""
    diarized_ok = False

    if diarizer.is_loaded and audio is not None and len(audio) > 0:
        try:
            progress("Running speaker diarization...")
            # The lock keeps a still-draining live-transcription chunk from
            # running Whisper concurrently with pyannote — serialising the two is
            # enough; neither model needs to be unloaded.
            with gpu_budget.GPU_LOCK:
                gpu_budget.log_vram("before diarize")
                segments = diarizer.diarize(audio, num_speakers=num_speakers)
            logger.info("Diarization found %d segments.", len(segments))

            # Return pyannote's cached blocks (its high-water mark) before the
            # per-segment Whisper pass. The model itself stays on the GPU.
            diarizer.release_cache()

            if segments:
                labeled = diarizer.build_labeled_transcript(
                    audio=audio,
                    segments=segments,
                    transcriber=transcriber,
                    on_progress=progress,
                )
                if labeled.strip():
                    transcript_for_summary = labeled
                    diarized_ok = True
                    diarized_path = trainee.diarized_transcript_path(meeting_date_str)
                    write_text(
                        diarized_path,
                        f"# Meeting Transcript (Diarized): {trainee.name} — {meeting_date_str}\n\n"
                        f"{labeled}\n",
                    )
                    logger.info("Saved diarized transcript to %s", diarized_path.name)
                else:
                    logger.warning("Diarized transcript was empty; will fall back.")
        except Exception:
            logger.exception("Diarization failed; will fall back to full-audio Whisper.")
            # An out-of-memory here is expected behaviour, not a crash: the VRAM
            # cap converts what used to be a desktop-freezing WDDM paging storm
            # into a catchable error. Free whatever pyannote still holds.
            diarizer.release_cache()
    elif not diarizer.is_loaded:
        logger.warning("Diarizer not ready; will fall back to full-audio Whisper.")

    if not diarized_ok:
        if audio is not None and len(audio) > 0 and transcriber.is_loaded:
            progress("Diarization unavailable — transcribing full audio...")
            logger.info("Running full-audio Whisper fallback (%d samples).", len(audio))
            try:
                # Windowed, so a 90-minute meeting doesn't become one enormous
                # allocation.
                transcript_for_summary = transcriber.transcribe_long(
                    audio, on_progress=progress
                )
            except Exception:
                logger.exception("Full-audio Whisper fallback failed.")
                transcript_for_summary = ""

        if not transcript_for_summary.strip():
            logger.warning("Full-audio fallback empty; using provided fallback text.")
            transcript_for_summary = fallback_text

        # Save it too, so "keep/send transcript" still has something to keep and
        # attach when diarization was unavailable. It has no speaker labels, so it
        # goes to the plain transcript path, not the diarized one.
        if transcript_for_summary.strip():
            try:
                plain_path = trainee.transcript_path(meeting_date_str)
                write_text(
                    plain_path,
                    f"# Meeting Transcript (no speaker labels; diarization was "
                    f"unavailable): {trainee.name} — {meeting_date_str}\n\n"
                    f"{transcript_for_summary}\n",
                )
                logger.info("Saved undiarized transcript to %s", plain_path.name)
            except Exception:
                logger.exception("Could not save the undiarized transcript (continuing).")

    return transcript_for_summary


def generate_and_deliver_summary(
    config,
    trainee: Trainee,
    transcript_for_summary: str,
    meeting_date_str: str,
    previous_summary_text: Optional[str] = None,
    profile_text: Optional[str] = None,
    keep_transcripts: bool = False,
    resolved_items: Optional[list[str]] = None,
    cleanup_audio_path: Optional[Path] = None,
    on_progress: Optional[ProgressFn] = None,
) -> Path:
    """
    Generate the summary with Claude, strip/apply the speaker assignment, assign
    action-item IDs, write the summary, email it, and clean up transient files.
    Returns the saved summary path.

    Raises SummaryGenerationError (from generate_summary) on API failure — the
    caller decides whether to retry. This function is idempotent, so a retry can
    re-invoke it with the same transcript without re-diarizing.

    cleanup_audio_path: a WAV to delete on success (the live flow's temp file).
    Pass None when the source audio is a user-owned file that must be preserved.
    """
    def progress(msg: str, done: Optional[int] = None, total: Optional[int] = None) -> None:
        if on_progress:
            on_progress(msg, done, total)

    progress("Generating summary with Claude...")
    summary_md = generate_summary(
        config=config,
        trainee=trainee,
        transcript_text=transcript_for_summary,
        previous_summary_text=previous_summary_text,
        profile_text=profile_text,
        meeting_date=meeting_date_str,
        resolved_items=resolved_items,
    )
    summary_path = trainee.summary_path(meeting_date_str)

    # Parse and strip the speaker-assignment comment Claude may have added.
    summary_md, speaker_map = _extract_speaker_assignment(summary_md)
    if speaker_map:
        logger.info("Claude speaker assignment: %s", speaker_map)
        _relabel_transcript(
            trainee.diarized_transcript_path(meeting_date_str), speaker_map
        )

    # Assign sequential IDs to this meeting's new action items.
    summary_md = _assign_action_item_ids(summary_md, meeting_date_str)
    write_text(summary_path, summary_md)

    # Always attach the summary; transcripts only if the user opted to keep them.
    email_attachments = [summary_path]
    if keep_transcripts:
        for p in (
            trainee.transcript_path(meeting_date_str),
            trainee.diarized_transcript_path(meeting_date_str),
        ):
            if p.exists():
                email_attachments.append(p)

    try:
        send_summary_email(
            config=config,
            trainee_name=trainee.name,
            trainee_email=trainee.email() or "",
            supervisor_email=config.supervisor_email,
            meeting_date=meeting_date_str,
            summary_text=summary_md,
            attachments=email_attachments,
        )
    except EmailError as e:
        logger.warning("Could not send summary email: %s", e)
    except Exception:
        logger.exception("Unexpected error sending summary email")

    # After the email, so a failure here can never delay or block delivery, and
    # after the relabel, so the extractor sees real names rather than "Speaker 2".
    _extract_lab_knowledge(
        config, trainee, transcript_for_summary, speaker_map, meeting_date_str, progress,
    )

    _cleanup_transient_files(trainee, meeting_date_str, keep_transcripts, cleanup_audio_path)
    return summary_path


def generate_and_deliver_oneoff_summary(
    config,
    meeting,
    transcript_for_summary: str,
    meeting_date_str: str,
    keep_transcripts: bool = True,
    cleanup_audio_path: Optional[Path] = None,
    on_progress: Optional[ProgressFn] = None,
) -> tuple[Path, Optional[str]]:
    """
    One-off-meeting counterpart of generate_and_deliver_summary(): load the context
    documents, summarize, apply the (confidence-gated) speaker mapping, assign
    action-item IDs, write, email every attendee plus the supervisor, clean up.

    Returns (summary_path, email_problem). email_problem is None when the email
    went out, else a short reason: emailing the attendees is the point of a one-off
    meeting, so the job reports a failed send instead of only logging it.

    No lab-knowledge extraction: that prompt is written around a professor/trainee
    1:1 and would misread a multi-party meeting. Raises SummaryGenerationError on
    API failure; idempotent, so Retry can re-enter it.
    """
    def progress(msg: str, done: Optional[int] = None, total: Optional[int] = None) -> None:
        if on_progress:
            on_progress(msg, done, total)

    details = meeting.details
    context = None
    if details.context_files:
        progress("Reading context documents...")
        context = load_context(details.context_files)

    progress("Generating summary with Claude...")
    summary_md = generate_oneoff_summary(
        config=config,
        meeting=meeting,
        transcript_text=transcript_for_summary,
        context=context,
    )

    summary_md, speaker_map = _extract_speaker_assignment(summary_md)
    if speaker_map:
        logger.info("Claude speaker assignment: %s", speaker_map)
        conflicts = speaker_map_conflicts(transcript_for_summary, speaker_map)
        if conflicts:
            # The transcript goes to every attendee: leave generic labels rather
            # than risk naming the wrong person.
            logger.warning(
                "Discarding speaker assignment; it contradicts the transcript:\n  %s",
                "\n  ".join(conflicts),
            )
            speaker_map = {}
        else:
            _relabel_transcript(meeting.diarized_transcript_path(meeting_date_str), speaker_map)

    summary_md = _assign_action_item_ids(summary_md, meeting_date_str)
    if context and context.notes:
        # Visible in the saved file and the email, so nobody assumes Claude read a
        # document it never received.
        summary_md = summary_md.rstrip() + "\n\n---\n*Context documents:* " + " ".join(
            context.notes
        ) + "\n"
    summary_path = meeting.summary_path(meeting_date_str)
    write_text(summary_path, summary_md)

    attachments = [summary_path]
    if keep_transcripts:
        for p in (
            meeting.diarized_transcript_path(meeting_date_str),
            meeting.transcript_path(meeting_date_str),
        ):
            if p.exists():
                attachments.append(p)

    recipients = list(details.emails)
    if config.supervisor_email and config.supervisor_email.lower() not in {
        r.lower() for r in recipients
    }:
        recipients.append(config.supervisor_email)

    email_problem: Optional[str] = None
    progress("Emailing summary...")
    if not getattr(config, "smtp_host", ""):
        email_problem = "smtp_host is not configured"
    elif not recipients:
        email_problem = "no recipients"
    else:
        try:
            send_email(
                config=config,
                subject=f"Meeting Summary: {details.name} — {details.date}",
                body_markdown=summary_md,
                recipients=recipients,
                attachments=attachments,
            )
        except EmailError as e:
            logger.warning("Could not send one-off summary email: %s", e)
            email_problem = str(e)
        except Exception as e:
            logger.exception("Unexpected error sending one-off summary email")
            email_problem = str(e)

    _cleanup_transient_files(meeting, meeting_date_str, keep_transcripts, cleanup_audio_path)
    return summary_path, email_problem


def _extract_lab_knowledge(
    config,
    trainee: Trainee,
    transcript_for_summary: str,
    speaker_map: dict[str, str],
    meeting_date_str: str,
    progress,
) -> None:
    """
    Harvest durable lab knowledge into its own file (see ai/lab_knowledge.py).

    Best-effort by design: this is a side artifact, so any failure is logged and
    swallowed rather than surfaced as a job failure — the summary has already been
    written and emailed by this point.
    """
    try:
        progress("Extracting lab knowledge...")
        # The speaker map is only applied to the transcript *file* above; apply it
        # to the in-memory copy too so bullets can attribute facts to real people.
        transcript = _apply_speaker_map(transcript_for_summary, speaker_map)
        bullets = extract_lab_knowledge(
            config=config,
            trainee=trainee,
            transcript_text=transcript,
            meeting_date=meeting_date_str,
        )
        if bullets:
            write_lab_knowledge(config, trainee, meeting_date_str, bullets)
        else:
            logger.info("No lab-knowledge file written for %s.", meeting_date_str)
    except Exception:
        logger.exception("Lab-knowledge extraction failed (summary unaffected).")


def _cleanup_transient_files(
    trainee: Trainee,
    meeting_date_str: str,
    keep_transcripts: bool,
    cleanup_audio_path: Optional[Path],
) -> None:
    """Delete the temp audio WAV (if given) and, unless kept, the transcripts."""
    if cleanup_audio_path is not None:
        try:
            if cleanup_audio_path.exists():
                cleanup_audio_path.unlink()
                logger.info("Deleted %s", cleanup_audio_path.name)
        except Exception:
            logger.exception("Failed to delete %s", cleanup_audio_path)

    if not keep_transcripts:
        for path in (
            trainee.transcript_path(meeting_date_str),
            trainee.diarized_transcript_path(meeting_date_str),
        ):
            try:
                if path.exists():
                    path.unlink()
                    logger.info("Deleted %s", path.name)
            except Exception:
                logger.exception("Failed to delete %s", path)
