"""
Runs a complete post-meeting pipeline as a background Job.

This is the seam that lets the professor start the next meeting while the previous
one is still being processed. Everything that used to live on `MeetingScreen`
after "End Meeting" — saving the WAV, writing the live transcript, diarizing,
summarizing, emailing, cleanup — happens here on a worker thread, reporting into a
`Job` rather than into a screen widget. Nothing in this module touches tkinter, so
the screen that started the work can be destroyed immediately.

Both entry points use it:
- the live meeting (`gui/meeting_screen.py`), passing the recorded audio array;
- "Process Recording…" (`gui/trainee_detail_screen.py`), passing a file path.

The two pipeline stages stay split so a Claude/API failure can be retried without
re-running diarization: `Job.on_retry` is wired to just the summary stage, with the
already-built transcript captured.
"""
import logging
import queue
import shutil
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional, Union

import numpy as np

from ai.summarizer import SummaryGenerationError
from diarization.diarizer import DiarizationLoadError
from processing import pipeline
from processing.jobs import Job, JobRegistry
from storage.file_io import load_wav, save_wav, write_text
from storage.oneoff import OneOffMeeting, find_transcript
from storage.trainee import Trainee

logger = logging.getLogger(__name__)


@dataclass
class MeetingJobSpec:
    """Everything the worker needs. Assembled on the main thread, then read-only."""

    config: Any
    transcriber: Any
    diarizer: Any
    # Who the meeting was with: a Trainee for a 1:1, or a OneOffMeeting, which
    # switches the summary stage to the one-off prompt and attendee email.
    trainee: Union[Trainee, OneOffMeeting]
    meeting_date_str: str

    # Exactly one audio source. `audio` is the live recording already in memory;
    # `audio_source_path` is a user-supplied file the worker decodes itself.
    audio: Optional[np.ndarray] = None
    audio_source_path: Optional[Path] = None

    num_speakers: Optional[int] = 2   # None = let pyannote estimate the count
    keep_transcripts: bool = False
    resolved_items: Optional[list[str]] = None
    previous_summary_text: Optional[str] = None
    profile_text: Optional[str] = None

    # Where to save the recording (live meetings only — an imported file is left
    # where the user put it), and which WAV to delete on success.
    save_audio_to: Optional[Path] = None
    cleanup_audio_path: Optional[Path] = None

    # Imported recordings trigger a lazy diarizer load; live meetings already did
    # it when recording began.
    load_diarizer: bool = False

    # Called once the job reaches a terminal state, on the main thread. Used to
    # release the reserved meeting-date string.
    on_finished: Optional[Callable[[], None]] = None

    _state: dict = field(default_factory=dict)


# Work is processed strictly one meeting at a time by a single worker thread.
# Overlapping meetings only ever contended for the same GPU and the same few CPU
# threads, so running them concurrently made every meeting slower without
# finishing any of them sooner. Queueing keeps the app responsive (the point of
# the job system) while letting each meeting have the machine to itself.
_QUEUE: "queue.Queue[tuple]" = queue.Queue()
_WORKER: Optional[threading.Thread] = None
_WORKER_LOCK = threading.Lock()


def start(registry: JobRegistry, spec: MeetingJobSpec) -> Job:
    """Register the job and queue it. Call on the main thread."""
    job = registry.create(f"{spec.trainee.name} — {spec.meeting_date_str}")
    _enqueue(registry, job, spec, _run_all)
    return job


def _enqueue(registry, job, spec, target) -> None:
    _ensure_worker()
    depth = _QUEUE.qsize()
    if depth:
        registry.report(job, f"Queued — {depth} meeting(s) ahead")
    else:
        registry.report(job, "Queued")
    _QUEUE.put((registry, job, spec, target))


def _ensure_worker() -> None:
    global _WORKER
    with _WORKER_LOCK:
        if _WORKER is None or not _WORKER.is_alive():
            _WORKER = threading.Thread(
                target=_worker_loop, daemon=True, name="MeetingJobWorker"
            )
            _WORKER.start()


def _worker_loop() -> None:
    """Drain the queue forever, one job at a time."""
    while True:
        registry, job, spec, target = _QUEUE.get()
        try:
            _guarded(registry, job, spec, target)
        finally:
            _QUEUE.task_done()


def _guarded(registry, job, spec, target) -> None:
    """Run `target`, converting any escaped exception into a failed job so a job
    can never silently vanish from the panel."""
    try:
        target(registry, job, spec)
    except Exception as e:
        logger.exception("Meeting job %d crashed.", job.id)
        registry.fail(job, f"Unexpected error: {e}")
        _finish(registry, spec)


def _finish(registry, spec) -> None:
    """Terminal-state hook (releases the reserved meeting-date string)."""
    if spec.on_finished is not None:
        registry.marshal(spec.on_finished)


def _run_all(registry: JobRegistry, job: Job, spec: MeetingJobSpec) -> None:
    """Stage 0 (persist inputs) → stage 1 (transcript) → stage 2 (summary)."""

    def progress(message: str, done=None, total=None) -> None:
        registry.report(job, message, done, total)

    audio = spec.audio

    # Decode a user-supplied recording.
    if audio is None and spec.audio_source_path is not None:
        progress("Loading recording...")
        try:
            audio = load_wav(spec.audio_source_path, spec.config.audio_sample_rate)
        except Exception as e:
            logger.exception("Failed to load %s", spec.audio_source_path)
            registry.fail(job, f"Could not read the audio file: {e}")
            _finish(registry, spec)
            return
        if audio is None or len(audio) == 0:
            registry.fail(job, "The selected file contained no audio.")
            _finish(registry, spec)
            return

    # Persist the recording and the live transcript before anything expensive, so
    # a crash mid-diarization still leaves the audio recoverable via
    # "Process Recording…". This is off the main thread now; a 90-minute WAV is
    # ~170 MB and used to stall the GUI on handoff.
    if spec.save_audio_to is not None and audio is not None and len(audio) > 0:
        progress("Saving audio...")
        try:
            save_wav(audio, spec.config.audio_sample_rate, spec.save_audio_to)
            logger.info("Audio saved to %s", spec.save_audio_to)
        except Exception:
            logger.exception("Failed to save audio WAV (continuing).")

    if spec.load_diarizer:
        progress("Loading speaker diarization model...")
        try:
            spec.diarizer.load_pipeline(on_progress=lambda m: progress(m))
        except DiarizationLoadError as e:
            # Not fatal: the pipeline falls back to a plain full-audio pass.
            logger.warning("Diarizer unavailable: %s", e)

    transcript = pipeline.build_transcript_for_summary(
        config=spec.config,
        transcriber=spec.transcriber,
        diarizer=spec.diarizer,
        trainee=spec.trainee,
        audio=audio,
        meeting_date_str=spec.meeting_date_str,
        num_speakers=spec.num_speakers,
        # No live transcript any more, so the chain is diarize -> windowed
        # full-audio Whisper. There is no third rung to fall back to.
        fallback_text="",
        on_progress=progress,
    )
    spec._state["transcript"] = transcript

    _run_summary_stage(registry, job, spec)


def _run_summary_stage(registry: JobRegistry, job: Job, spec: MeetingJobSpec) -> None:
    """
    Summary → relabel → lab knowledge → email → cleanup.

    Idempotent, so the Retry button can re-enter it with the transcript already
    built. Reached directly on retry, skipping diarization entirely.
    """
    def progress(message: str, done=None, total=None) -> None:
        registry.report(job, message, done, total)

    transcript = spec._state.get("transcript", "")
    if not transcript.strip():
        # A silent recording (e.g. macOS microphone permission denied, which
        # records zeros without an error) would otherwise become a summary written
        # from the notes and context files alone, emailed to everyone. The WAV is
        # left in place: cleanup only happens after a successful summary.
        kept = spec.save_audio_to or spec.audio_source_path
        registry.fail(
            job,
            "No speech was transcribed, so nothing was summarized or emailed. "
            "Check the microphone (and its permission)."
            + (f" Audio kept at {kept}." if kept else ""),
        )
        _finish(registry, spec)
        return
    if isinstance(spec.trainee, OneOffMeeting):
        if not spec.trainee.details.generate_summary:
            _run_transcript_only_stage(registry, job, spec)
            return
        _run_oneoff_summary_stage(registry, job, spec, transcript, progress)
        return
    try:
        summary_path = pipeline.generate_and_deliver_summary(
            config=spec.config,
            trainee=spec.trainee,
            transcript_for_summary=transcript,
            meeting_date_str=spec.meeting_date_str,
            previous_summary_text=spec.previous_summary_text,
            profile_text=spec.profile_text,
            keep_transcripts=spec.keep_transcripts,
            resolved_items=spec.resolved_items,
            cleanup_audio_path=spec.cleanup_audio_path,
            on_progress=progress,
        )
    except SummaryGenerationError as e:
        registry.fail(job, str(e), on_retry=lambda: _retry(registry, job, spec))
        _finish(registry, spec)
        return
    except Exception as e:
        logger.exception("Unexpected error in summary stage.")
        registry.fail(
            job, f"Unexpected error: {e}",
            on_retry=lambda: _retry(registry, job, spec),
        )
        _finish(registry, spec)
        return

    registry.succeed(job, f"Saved {summary_path.name}", result_path=summary_path)
    _finish(registry, spec)


def _run_transcript_only_stage(registry, job, spec) -> None:
    """One-off with "Generate a summary" unchecked: no Claude call, no email. The
    transcript build already wrote the file into the meeting folder; for an
    imported recording, also put a copy next to the source audio, which is where
    someone processing a Zoom file will look for it."""
    meeting = spec.trainee
    transcript_path = find_transcript(meeting)
    if transcript_path is None:
        registry.fail(job, "The transcript file was not written; see meetingtracker.log.")
        _finish(registry, spec)
        return

    note = ""
    if spec.audio_source_path is not None:
        dest = spec.audio_source_path.parent / transcript_path.name
        try:
            if dest.exists():
                note = f" (not copied beside the audio: {dest.name} already exists)"
            else:
                shutil.copy2(transcript_path, dest)
                note = f", copy at {dest}"
                logger.info("Copied transcript beside the source audio: %s", dest)
        except Exception as e:
            logger.exception("Could not copy transcript beside %s", spec.audio_source_path)
            note = f" (could not copy beside the audio: {e})"

    pipeline._cleanup_transient_files(meeting, spec.meeting_date_str, True, spec.cleanup_audio_path)
    registry.succeed(job, f"Transcript only: saved {transcript_path.name}{note}",
                     result_path=transcript_path)
    _finish(registry, spec)


def _run_oneoff_summary_stage(registry, job, spec, transcript, progress) -> None:
    try:
        summary_path, email_problem = pipeline.generate_and_deliver_oneoff_summary(
            config=spec.config,
            meeting=spec.trainee,
            transcript_for_summary=transcript,
            meeting_date_str=spec.meeting_date_str,
            keep_transcripts=spec.keep_transcripts,
            cleanup_audio_path=spec.cleanup_audio_path,
            on_progress=progress,
        )
    except Exception as e:
        if not isinstance(e, SummaryGenerationError):
            logger.exception("Unexpected error in one-off summary stage.")
        registry.fail(job, str(e), on_retry=lambda: _retry(registry, job, spec))
        _finish(registry, spec)
        return

    if email_problem:
        # Succeeded (the summary exists and Open works), but say loudly that the
        # attendees did not get it.
        registry.succeed(
            job, f"Saved {summary_path.name}, but EMAIL NOT SENT: {email_problem}",
            result_path=summary_path,
        )
    else:
        registry.succeed(job, f"Saved and emailed {summary_path.name}", result_path=summary_path)
    _finish(registry, spec)


def _retry(registry: JobRegistry, job: Job, spec: MeetingJobSpec) -> None:
    """Re-queue only the summary stage. Main thread (from the Retry button)."""
    registry.restart(job, "Retrying summary...")
    _enqueue(registry, job, spec, _run_summary_stage)
