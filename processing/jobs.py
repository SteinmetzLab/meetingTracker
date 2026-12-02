"""
Background-job registry, so post-meeting processing outlives the screen that
started it.

Why this exists: the post-meeting pipeline (diarize → re-transcribe → Claude →
email) runs for many minutes. It used to be owned by `MeetingScreen`, which
reported progress with `self.after(...)` on its own widget — so the screen had to
stay alive until the pipeline finished, and the professor could not start the next
meeting until the previous one had been summarized and emailed. (The workaround
was to run a second copy of the app, which doubled VRAM; see the resource-caps
notes in CLAUDE.md.)

Jobs move ownership to the app: a worker thread reports into a `Job`, the `Job`
notifies subscribers, and the screen that started it is free to be destroyed.

Tk-free by design — the registry takes a `marshal` callable (the app passes
`MeetingTrackerApp.call_soon`), so every mutation lands on the main thread
without this module importing tkinter. Job state is therefore only ever read or
written on the main thread; worker threads never touch it directly.
"""
import logging
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional

logger = logging.getLogger(__name__)

RUNNING = "running"
DONE = "done"
FAILED = "failed"


@dataclass
class Job:
    """One unit of background work, as displayed to the user."""

    id: int
    label: str                                   # e.g. "Sam — 2026-07-30"
    status: str = "Starting..."
    state: str = RUNNING
    done: Optional[int] = None                   # completed steps, when countable
    total: Optional[int] = None                  # total steps, when countable
    error: Optional[str] = None
    result_path: Optional[Path] = None
    on_retry: Optional[Callable[[], None]] = None
    _extra: dict = field(default_factory=dict)

    @property
    def fraction(self) -> Optional[float]:
        """Completion in [0, 1], or None when the stage has no countable steps
        (diarization and the Claude call are both opaque)."""
        if self.done is None or not self.total:
            return None
        return max(0.0, min(1.0, self.done / self.total))

    @property
    def is_active(self) -> bool:
        return self.state == RUNNING


class JobRegistry:
    """
    Holds the live job list and notifies subscribers when it changes.

    `create` and `dismiss` are main-thread calls. `report`, `succeed`, and `fail`
    are safe to call from any thread — they marshal onto the main thread.
    """

    def __init__(self, marshal: Callable[[Callable[[], None]], None]):
        self._marshal = marshal
        self._jobs: list[Job] = []
        self._subscribers: list[Callable[[], None]] = []
        self._id_lock = threading.Lock()
        self._next_id = 1

    # -- read (main thread) ------------------------------------------------

    def jobs(self) -> list[Job]:
        return list(self._jobs)

    def active_count(self) -> int:
        return sum(1 for j in self._jobs if j.is_active)

    def marshal(self, fn: Callable[[], None]) -> None:
        """Run `fn` on the main thread. Safe to call from a worker."""
        self._marshal(fn)

    def subscribe(self, callback: Callable[[], None]) -> None:
        self._subscribers.append(callback)

    def unsubscribe(self, callback: Callable[[], None]) -> None:
        if callback in self._subscribers:
            self._subscribers.remove(callback)

    # -- mutate ------------------------------------------------------------

    def create(self, label: str) -> Job:
        """Register a new running job. Call from the main thread."""
        with self._id_lock:
            job_id = self._next_id
            self._next_id += 1
        job = Job(id=job_id, label=label)
        self._jobs.append(job)
        logger.info("Job %d started: %s", job.id, label)
        self._notify()
        return job

    def report(
        self,
        job: Job,
        message: str,
        done: Optional[int] = None,
        total: Optional[int] = None,
    ) -> None:
        """Progress update. Thread-safe. `done`/`total` drive the progress bar;
        omit them for stages with no countable steps."""
        def apply() -> None:
            job.status = message
            job.done = done
            job.total = total
            self._notify()
        self._marshal(apply)

    def succeed(self, job: Job, message: str, result_path: Optional[Path] = None) -> None:
        """Thread-safe. Marks the job complete; the panel auto-dismisses it."""
        def apply() -> None:
            job.state = DONE
            job.status = message
            job.done = job.total = None
            job.result_path = result_path
            job.error = None
            job.on_retry = None
            logger.info("Job %d finished: %s", job.id, message)
            self._notify()
        self._marshal(apply)

    def fail(
        self,
        job: Job,
        error: str,
        on_retry: Optional[Callable[[], None]] = None,
    ) -> None:
        """
        Thread-safe. Marks the job failed and, when a retry is possible, attaches
        the callable that reruns it.

        Deliberately not a modal dialog: a failure can land while the professor is
        mid-recording with the next trainee, and a messagebox stealing focus then
        would be worse than the failure. The job row carries the Retry button
        instead, so it waits until someone looks at it.
        """
        def apply() -> None:
            job.state = FAILED
            job.status = "Failed"
            job.error = error
            job.done = job.total = None
            job.on_retry = on_retry
            logger.error("Job %d failed: %s", job.id, error)
            self._notify()
        self._marshal(apply)

    def restart(self, job: Job, message: str = "Retrying...") -> None:
        """Flip a failed job back to running (used by the Retry button)."""
        job.state = RUNNING
        job.status = message
        job.error = None
        job.on_retry = None
        self._notify()

    def dismiss(self, job: Job) -> None:
        """Remove a finished or failed job from the list. Main thread."""
        if job in self._jobs:
            self._jobs.remove(job)
            self._notify()

    def _notify(self) -> None:
        for cb in list(self._subscribers):
            try:
                cb()
            except Exception:
                logger.exception("Job subscriber raised; continuing.")
