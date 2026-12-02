import logging
import queue
import threading
import tkinter as tk
from tkinter import messagebox
from typing import Optional

from config import Config
from diarization.diarizer import Diarizer, DiarizationLoadError
from processing.jobs import JobRegistry
from storage.trainee import Trainee
from transcription.transcriber import Transcriber, WhisperLoadError

logger = logging.getLogger(__name__)


class MeetingTrackerApp(tk.Tk):
    """Root window and screen router."""

    def __init__(self, config: Config):
        super().__init__()
        self.config_ = config  # avoid shadowing tk.Widget.config
        self.title("Meeting Tracker")
        self.geometry("960x680")
        self.minsize(700, 500)

        # Shared transcriber instance (model loaded once at startup)
        self.transcriber = Transcriber(config)
        self.whisper_status: str = "Loading Whisper model..."
        self.whisper_ready: bool = False
        self.whisper_error: Optional[str] = None

        # Diarizer — loaded lazily when recording begins (not at startup)
        self.diarizer = Diarizer(config)
        self._diarizer_load_started: bool = False

        # Worker threads never touch Tk directly: they hand callables to
        # call_soon(), and the main thread drains them. Calling root.after() from a
        # worker thread happens to work with Windows Tk but can crash macOS Tk
        # (Cocoa), and this app now also runs on a Mac.
        self._calls: "queue.SimpleQueue" = queue.SimpleQueue()
        self.after(30, self._drain_calls)

        self._current_screen: Optional[tk.Frame] = None
        self._status_callbacks: list = []  # screens can subscribe to status updates

        # Background meeting jobs. The panel is packed on the root and the screens
        # live inside a separate host frame, so post-meeting processing stays
        # visible while the user navigates away and starts the next meeting.
        # Pack order matters: the panel claims the bottom edge first, then the
        # host expands into everything above it.
        self.jobs = JobRegistry(marshal=self.call_soon)
        from gui.job_panel import JobPanel  # local import: avoids a cycle via widgets
        self._job_panel = JobPanel(self, self.jobs)
        self._job_panel.pack(side=tk.BOTTOM, fill=tk.X)
        self._screen_host = tk.Frame(self)
        self._screen_host.pack(side=tk.TOP, fill=tk.BOTH, expand=True)

        # Meeting-date strings claimed by in-flight jobs. Trainee.next_meeting_
        # date_str() dedups against files on disk, but a second concurrent meeting
        # would compute its string before the first has written anything — both
        # would pick the same one and the second would overwrite the first.
        self._reserved_dates: set[tuple[str, str]] = set()
        self._reserve_lock = threading.Lock()

        # Closing the window (or Cmd+Q on the Mac) mid-recording used to drop the
        # recording silently: it only exists in memory until End Meeting. Queued
        # jobs die with the process too. Ask first in either case.
        self.protocol("WM_DELETE_WINDOW", self._on_close)
        try:
            self.createcommand("tk::mac::Quit", self._on_close)
        except tk.TclError:
            pass  # not Aqua Tk

        # Start loading Whisper in the background. Scheduled via after() rather
        # than started here: the loader reports back with self.after(), which
        # raises "main thread is not in main loop" if it finishes before
        # mainloop() begins. Whisper takes ~a minute so that window is tiny in
        # practice, but a warm cache or a stubbed load closes it instantly.
        self.after(0, lambda: threading.Thread(
            target=self._load_whisper,
            daemon=True,
            name="WhisperLoader",
        ).start())

    # ------------------------------------------------------------------
    # Cross-thread calls
    # ------------------------------------------------------------------

    def call_soon(self, fn, *args) -> None:
        """Run fn(*args) on the main thread. Safe to call from any thread."""
        self._calls.put((fn, args))

    def _drain_calls(self) -> None:
        while True:
            try:
                fn, args = self._calls.get_nowait()
            except queue.Empty:
                break
            try:
                fn(*args)
            except Exception:
                logger.exception("Error in main-thread callback %r", fn)
        try:
            self.after(30, self._drain_calls)
        except tk.TclError:
            pass  # root destroyed

    # ------------------------------------------------------------------
    # Meeting-date reservation
    # ------------------------------------------------------------------

    def reserve_meeting_date_str(self, trainee: Trainee, base: Optional[str] = None) -> str:
        """
        Claim a meeting-date string for a job that is about to start, excluding
        any already claimed by a running job. Release it with
        release_meeting_date_str() when the job reaches a terminal state.
        """
        with self._reserve_lock:
            taken = {d for folder, d in self._reserved_dates if folder == str(trainee.folder)}
            date_str = trainee.next_meeting_date_str(base=base, exclude=taken)
            self._reserved_dates.add((str(trainee.folder), date_str))
            return date_str

    def release_meeting_date_str(self, trainee: Trainee, date_str: str) -> None:
        with self._reserve_lock:
            self._reserved_dates.discard((str(trainee.folder), date_str))

    def _load_whisper(self) -> None:
        try:
            self.transcriber.load_model(
                on_progress=lambda msg: self.call_soon(self._on_whisper_progress, msg)
            )
            self.call_soon(self._on_whisper_ready)
        except WhisperLoadError as e:
            self.call_soon(self._on_whisper_error, str(e))
        except Exception as e:
            logger.exception("Unexpected error loading Whisper model")
            self.call_soon(self._on_whisper_error, str(e))

    def _on_whisper_progress(self, message: str) -> None:
        self.whisper_status = message
        self._notify_status(message)

    def _on_whisper_ready(self) -> None:
        self.whisper_ready = True
        msg = f"Whisper '{self.config_.whisper_model_size}' model ready."
        self.whisper_status = msg
        self._notify_status(msg)

    def _on_whisper_error(self, error: str) -> None:
        self.whisper_error = error
        self.whisper_status = f"Whisper error: {error}"
        self._notify_status(self.whisper_status)
        logger.error("Whisper load error: %s", error)

    def _notify_status(self, message: str) -> None:
        """Broadcast a status message to any registered status bars."""
        for cb in list(self._status_callbacks):
            try:
                cb(message)
            except Exception:
                pass

    def register_status_callback(self, cb) -> None:
        self._status_callbacks.append(cb)

    def unregister_status_callback(self, cb) -> None:
        self._status_callbacks.discard(cb) if hasattr(self._status_callbacks, 'discard') else None
        if cb in self._status_callbacks:
            self._status_callbacks.remove(cb)

    def start_loading_diarizer(self) -> None:
        """
        Kick off diarization pipeline loading in the background.
        Called when recording begins so the model is ready by meeting end.
        Safe to call multiple times — loads only once.
        """
        if self._diarizer_load_started or self.diarizer.is_loaded:
            return
        self._diarizer_load_started = True
        threading.Thread(
            target=self._load_diarizer,
            daemon=True,
            name="DiarizationLoader",
        ).start()

    def _load_diarizer(self) -> None:
        try:
            self.diarizer.load_pipeline()
            logger.info("Diarization pipeline ready.")
        except DiarizationLoadError as e:
            logger.warning("Diarization pipeline failed to load: %s", e)
        except Exception:
            logger.exception("Unexpected error loading diarization pipeline")

    def _on_close(self) -> None:
        recording = bool(getattr(self._current_screen, "_recording", False))
        busy = self.jobs.active_count()
        worries = []
        if recording:
            worries.append("A meeting is still RECORDING. Quitting now discards the "
                           "recording; press End Meeting first to keep it.")
        if busy:
            worries.append(f"{busy} meeting(s) are still processing or queued and "
                           "will stop unfinished.")
        if worries and not messagebox.askyesno(
            "Quit Meeting Tracker?", "\n\n".join(worries) + "\n\nQuit anyway?",
            icon=messagebox.WARNING, default=messagebox.NO,
        ):
            return
        self.destroy()

    def show_screen(self, screen_class, **kwargs) -> None:
        """
        Destroy the current screen and show a new one.

        Screens are constructed with the root as `parent` (they read `.config_`,
        `.jobs`, etc. off it) but packed into `_screen_host`, so the job panel
        below them is never disturbed.
        """
        if self._current_screen is not None:
            self._current_screen.destroy()
        screen = screen_class(self, **kwargs)
        screen.pack(in_=self._screen_host, fill=tk.BOTH, expand=True)
        self._current_screen = screen
