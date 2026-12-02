import logging
import sys
import time
import tkinter as tk
from datetime import date
from tkinter import font as tkfont
from tkinter import ttk
from typing import Optional

import numpy as np

from audio.recorder import AudioRecorder, MicrophoneError
from audio.trim import describe_duration, find_silence_gaps
from audio.trim import trim as trim_audio
from gui.action_items import build_checklist
from gui.widgets import FONT_UI, make_filled_button, make_scrolled_text, make_status_bar, render_markdown, show_error, make_link_button
from processing import meeting_job
from processing.meeting_job import MeetingJobSpec
from storage.file_io import ActionItem, read_text
from storage.resolved_items import ResolvedItemStore
from storage.trainee import Trainee

logger = logging.getLogger(__name__)


METER_WIDTH = 320
METER_HEIGHT = 18

AUTO_STOP_BG = "#C0392B"


class MeetingScreen(tk.Frame):
    """
    Active meeting screen.

    Phase 1 — Mic check: dropdown to select input device, live level meter.
    Phase 2 — Recording: reference tabs, End Meeting / End & Trim buttons.

    Subclassed by gui/oneoff_meeting_screen.py, which overrides the hooks marked
    "Hook:" below (title, tabs, bottom-bar options, finalize, back) and inherits
    the mic check, recording and trim flow unchanged.
    """

    # Forgotten-recording guard. After AUTO_STOP_AFTER_S of recording the screen
    # beeps, turns red and counts down AUTO_STOP_GRACE_S; "Keep going" restarts
    # the full interval, otherwise the recording stops and End & Trim opens so the
    # overheard tail can be cut. Class attributes so tests can shorten them.
    AUTO_STOP_AFTER_S = 3 * 60 * 60
    AUTO_STOP_GRACE_S = 2 * 60
    AUTO_STOP_BEEP_EVERY_S = 30

    def __init__(self, parent, trainee: Optional[Trainee]):
        super().__init__(parent, bg="#1A2332")
        self._app = parent
        self._trainee = trainee
        self._recorder = AudioRecorder(parent.config_)
        self._recording = False
        self._ending = False
        self._full_audio: Optional[np.ndarray] = None

        # Carried action items the advisor ticks off during the meeting. Ticks are
        # persisted per trainee, so items checked off between meetings arrive
        # already ticked and are not lost by closing the app.
        self._resolved_store = ResolvedItemStore(trainee) if trainee is not None else None
        self._carried_items: list[tuple[ActionItem, tk.BooleanVar]] = []

        # Mic check state
        self._monitor_stream = None
        self._current_rms: float = 0.0
        self._devices: list[dict] = []          # sounddevice device dicts
        self._selected_device_index: Optional[int] = None  # None = system default

        # Auto-stop state (monotonic clock, so it keeps counting through sleep).
        self._autostop_after_id = None
        self._autostop_warn_at: Optional[float] = None
        self._autostop_deadline: Optional[float] = None   # set while warning shows
        self._autostop_last_beep = 0.0

        self._build_ui()
        self.after(100, self._init_mic_check)

    # ------------------------------------------------------------------
    # UI construction
    # ------------------------------------------------------------------

    def _build_ui(self) -> None:
        today = date.today().isoformat()

        # Shared header
        header = tk.Frame(self, bg="#2C3E50", pady=14)
        header.pack(fill=tk.X)
        self._header = header

        # Back button — only meaningful during mic check; hidden once recording.
        self._back_btn = make_link_button(
            header, text="← Back", command=self._go_back,
            bg="#2C3E50", fg="#A9CCE3", active_bg="#1A252F", font=(FONT_UI, 11),
        )
        self._back_btn.pack(side=tk.LEFT, padx=(14, 0))

        title_font = tkfont.Font(family=FONT_UI, size=14, weight="bold")
        self._title_label = tk.Label(
            header,
            text=self._header_title(today),
            font=title_font, bg="#2C3E50", fg="#FFFFFF",
        )
        self._title_label.pack(side=tk.LEFT, padx=16)

        self._rec_indicator = tk.Label(
            header, text="",
            font=(FONT_UI, 11, "bold"),
            bg="#2C3E50", fg="#5D6D7E",
        )
        self._rec_indicator.pack(side=tk.RIGHT, padx=16)
        self._build_header_extras(header)

        # Phase 1: mic check frame
        self._mic_frame = tk.Frame(self, bg="#1A2332")
        self._mic_frame.pack(fill=tk.BOTH, expand=True)
        self._build_mic_check_ui(self._mic_frame)

        # Phase 2: recording frame (hidden initially)
        self._rec_frame = tk.Frame(self, bg="#1A2332")
        self._build_recording_ui(self._rec_frame)
        self._build_autostop_banner()

        # Status bar (always visible at bottom)
        self._status_label = tk.Label(
            self, text="Checking microphone...",
            font=(FONT_UI, 10), bg="#1A2332", fg="#5DADE2",
            anchor="w", padx=16,
        )
        self._status_label.pack(fill=tk.X, pady=(0, 4), side=tk.BOTTOM)

    def _build_mic_check_ui(self, parent: tk.Frame) -> None:
        """Phase 1: mic selector + level meter."""
        inner = tk.Frame(parent, bg="#1A2332")
        inner.place(relx=0.5, rely=0.45, anchor="center")

        tk.Label(
            inner, text="Microphone Check",
            font=(FONT_UI, 15, "bold"), bg="#1A2332", fg="#FFFFFF",
        ).pack(pady=(0, 20))

        # Mic dropdown
        row1 = tk.Frame(inner, bg="#1A2332")
        row1.pack(fill=tk.X, pady=(0, 6))
        tk.Label(row1, text="Input device:", font=(FONT_UI, 11),
                 bg="#1A2332", fg="#A9B7C6").pack(side=tk.LEFT, padx=(0, 10))
        self._mic_var = tk.StringVar()
        self._mic_combo = ttk.Combobox(
            row1, textvariable=self._mic_var,
            state="readonly", width=42, font=(FONT_UI, 11),
        )
        self._mic_combo.pack(side=tk.LEFT)
        self._mic_combo.bind("<<ComboboxSelected>>", self._on_device_selected)

        # Level meter
        tk.Label(
            inner, text="Input level:",
            font=(FONT_UI, 11), bg="#1A2332", fg="#A9B7C6",
        ).pack(anchor="w", pady=(16, 4))

        meter_bg = tk.Frame(inner, bg="#0D1117", bd=1, relief=tk.SUNKEN)
        meter_bg.pack(anchor="w")
        self._meter_canvas = tk.Canvas(
            meter_bg,
            width=METER_WIDTH, height=METER_HEIGHT,
            bg="#0D1117", highlightthickness=0,
        )
        self._meter_canvas.pack()

        # Tick marks at 25%, 50%, 75%, 100%
        for frac in (0.25, 0.5, 0.75, 1.0):
            x = int(frac * METER_WIDTH)
            self._meter_canvas.create_line(x, 0, x, METER_HEIGHT, fill="#333333")

        self._mic_error_label = tk.Label(
            inner, text="", font=(FONT_UI, 9),
            bg="#1A2332", fg="#E74C3C",
        )
        self._mic_error_label.pack(pady=(4, 0))

        tk.Label(
            inner,
            text="Speak normally — confirm the bar moves, then press Begin Recording.",
            font=(FONT_UI, 10), bg="#1A2332", fg="#5D6D7E",
        ).pack(pady=(14, 20))

        self._begin_btn = make_filled_button(
            inner, text="Begin Recording",
            command=self._on_begin_recording,
            bg="#1E8449", active_bg="#145A32",
            font=(FONT_UI, 12, "bold"), padx=20, pady=10,
        )
        self._begin_btn.pack()
        self._build_mic_check_extras(inner)

    # ------------------------------------------------------------------
    # Hooks (overridden by OneOffMeetingScreen)
    # ------------------------------------------------------------------

    def _header_title(self, today: str) -> str:
        """Hook: header text."""
        return f"Meeting with {self._trainee.name}  —  {today}"

    def _build_header_extras(self, header: tk.Frame) -> None:
        """Hook: extra header widgets, packed right of the title."""

    def _build_mic_check_extras(self, parent: tk.Frame) -> None:
        """Hook: extra widgets below Begin Recording."""

    def _build_reference_tabs(self, notebook: ttk.Notebook) -> None:
        """Hook: the tabs shown while recording."""
        # Tab 1: Action Items checklist (light) — tick items completed since
        # last meeting; ticked items are dropped from the new summary's section C.
        action_items_tab = tk.Frame(notebook, bg="white")
        notebook.add(action_items_tab, text="  Action Items  ")
        self._build_action_items_tab(action_items_tab)

        # Tab 2: Last Summary (light, markdown)
        summary_tab = tk.Frame(notebook, bg="white")
        notebook.add(summary_tab, text="  Last Summary  ")
        self._rec_summary_text = make_scrolled_text(
            summary_tab, bg="white", fg="#1C2833", font=(FONT_UI, 11)
        )
        self._rec_summary_text.pack(fill=tk.BOTH, expand=True, padx=8, pady=8)

    def _build_bottom_options(self, bottom: tk.Frame) -> None:
        """Hook: controls on the left of the recording bottom bar."""
        # Speakers count field
        spk_frame = tk.Frame(bottom, bg="#2C3E50")
        spk_frame.pack(side=tk.LEFT, padx=16)
        tk.Label(
            spk_frame, text="Speakers:",
            font=(FONT_UI, 11), bg="#2C3E50", fg="#A9B7C6",
        ).pack(side=tk.LEFT, padx=(0, 6))
        self._num_speakers_var = tk.StringVar(value="2")
        spk_entry = tk.Entry(
            spk_frame, textvariable=self._num_speakers_var,
            width=3, font=(FONT_UI, 11),
            justify="center",
        )
        spk_entry.pack(side=tk.LEFT)

        # Keep-transcripts checkbox. On by default: the transcripts are kept and
        # attached to the summary email.
        self._keep_transcripts_var = tk.BooleanVar(value=True)
        tk.Checkbutton(
            bottom, text="Keep & send transcript",
            variable=self._keep_transcripts_var,
            font=(FONT_UI, 11),
            bg="#2C3E50", fg="#A9B7C6",
            activebackground="#2C3E50", activeforeground="#FFFFFF",
            selectcolor="#1A2332",
            borderwidth=0, highlightthickness=0,
        ).pack(side=tk.LEFT, padx=12)

    def _build_recording_ui(self, parent: tk.Frame) -> None:
        """Phase 2: tabbed view (action items, last summary) + End Meeting button.

        There is deliberately no live transcript. Transcribing the first minute
        of audio was only ever a smoke signal that the mic was working, and it
        competed with a previous meeting's diarization for the same GPU. The mic
        check before recording already proves the audio path.
        """
        self._rec_notebook = ttk.Notebook(parent)
        self._rec_notebook.pack(fill=tk.BOTH, expand=True, padx=12, pady=(8, 0))
        self._build_reference_tabs(self._rec_notebook)

        bottom = tk.Frame(parent, bg="#2C3E50", pady=10)
        bottom.pack(fill=tk.X, side=tk.BOTTOM)

        self._end_btn = make_filled_button(
            bottom, text="End Meeting", command=self._on_end_meeting,
            bg="#C0392B", active_bg="#922B21",
            font=(FONT_UI, 12, "bold"), padx=20, pady=8,
        )
        self._end_btn.pack(side=tk.RIGHT, padx=16)

        # For when End Meeting was forgotten and the tail of the recording caught
        # whatever was said in the room afterwards.
        self._trim_btn = make_filled_button(
            bottom, text="End & Trim…", command=self._on_end_and_trim,
            bg="#5D6D7E", active_bg="#46545F",
            font=(FONT_UI, 10), padx=12, pady=7,
        )
        self._trim_btn.pack(side=tk.RIGHT, padx=(0, 4))

        self._build_bottom_options(bottom)

    def _build_action_items_tab(self, tab: tk.Frame) -> None:
        """
        Populate the Action Items tab: a grouped checklist of last meeting's
        action items. Ticked items are dropped from the new summary's section C.

        Boxes arrive pre-ticked for anything already checked off between meetings
        on the trainee detail screen, and ticking here writes back to that same
        store — so the two screens can never disagree.
        """
        latest = self._trainee.latest_summary()
        summary_text = read_text(latest) if latest else ""
        self._carried_items = build_checklist(
            tab, self._trainee, summary_text, self._resolved_store,
            hint="Tick items completed since the last meeting — ticked items are "
                 "dropped from the new summary's carried-forward list. Ticks made "
                 "here and between meetings are remembered.",
        )

    # ------------------------------------------------------------------
    # Phase 1: mic check
    # ------------------------------------------------------------------

    def _init_mic_check(self) -> None:
        """Populate device list and start level monitor on default device."""
        try:
            import sounddevice as sd
        except ImportError:
            self._set_status("sounddevice not installed.")
            return

        all_devices = sd.query_devices()
        self._devices = [
            {"index": i, "name": d["name"], "raw": d}
            for i, d in enumerate(all_devices)
            if d.get("max_input_channels", 0) > 0
        ]

        if not self._devices:
            self._mic_error_label.config(text="No input devices found.")
            self._begin_btn.disable()
            return

        # Build dropdown labels: "System Default" first, then each device
        labels = ["System Default"] + [d["name"] for d in self._devices]
        self._mic_combo["values"] = labels
        self._mic_combo.current(0)
        self._selected_device_index = None  # system default

        self._start_level_monitor(device=None)
        self._poll_level_meter()
        self._set_status("Select a microphone and confirm the level meter responds to speech.")

    def _on_device_selected(self, event=None) -> None:
        idx = self._mic_combo.current()
        if idx == 0:
            self._selected_device_index = None  # system default
        else:
            self._selected_device_index = self._devices[idx - 1]["index"]
        self._stop_level_monitor()
        self._start_level_monitor(device=self._selected_device_index)

    def _start_level_monitor(self, device: Optional[int]) -> None:
        try:
            import sounddevice as sd
            self._monitor_stream = sd.InputStream(
                device=device,
                samplerate=self._app.config_.audio_sample_rate,
                channels=1,
                dtype="float32",
                callback=self._level_callback,
                blocksize=512,
            )
            self._monitor_stream.start()
            self._mic_error_label.config(text="")
        except Exception as e:
            self._mic_error_label.config(text=f"Could not open device: {e}")
            self._monitor_stream = None

    def _level_callback(self, indata: np.ndarray, frames: int, time_info, status) -> None:
        """Runs on sounddevice audio thread — just compute RMS."""
        self._current_rms = float(np.sqrt(np.mean(indata ** 2)))

    def _poll_level_meter(self) -> None:
        """Update the level meter canvas every 80ms while in mic-check phase."""
        if self._recording or not self.winfo_exists():
            return  # stop polling once recording starts or the screen is gone

        level = min(self._current_rms * 15, 1.0)  # scale RMS to 0–1
        bar_width = int(level * METER_WIDTH)

        self._meter_canvas.delete("bar")
        if bar_width > 2:
            if level < 0.55:
                color = "#2ECC71"    # green — good
            elif level < 0.85:
                color = "#F39C12"    # yellow — loud
            else:
                color = "#E74C3C"    # red — clipping
            self._meter_canvas.create_rectangle(
                0, 2, bar_width, METER_HEIGHT - 2,
                fill=color, outline="", tags="bar",
            )

        self.after(80, self._poll_level_meter)

    def _stop_level_monitor(self) -> None:
        if self._monitor_stream is not None:
            try:
                self._monitor_stream.stop()
                self._monitor_stream.close()
            except Exception:
                pass
            self._monitor_stream = None
        self._current_rms = 0.0

    def _on_begin_recording(self) -> None:
        """Transition from mic-check phase to recording phase."""
        self._back_btn.pack_forget()  # no going back once recording starts
        self._stop_level_monitor()
        self._mic_frame.pack_forget()
        self._rec_frame.pack(fill=tk.BOTH, expand=True)
        self._populate_reference_tabs()
        self._start_recording()

    def _populate_reference_tabs(self) -> None:
        """Hook: load the last summary into the read-only reference tab."""
        latest = self._trainee.latest_summary()
        summary_text = read_text(latest) if latest else ""
        if summary_text:
            summary_label = f"**Last summary:** {latest.name}\n\n{summary_text}"
        else:
            summary_label = "(No previous meeting summary found.)"
        render_markdown(self._rec_summary_text, summary_label, font=(FONT_UI, 11))

    # ------------------------------------------------------------------
    # Phase 2: recording
    # ------------------------------------------------------------------

    def _start_recording(self) -> None:
        try:
            # No on_chunk callback: nothing is transcribed live. The recorder's
            # dispatcher still runs, accumulating the full audio for the end.
            self._recorder.start(device=self._selected_device_index)
        except MicrophoneError as e:
            show_error("Microphone Error", str(e))
            self._go_back()
            return

        self._recording = True
        self._rec_indicator.config(text="⬤  RECORDING", fg="#E74C3C")
        self._set_status(
            "Recording... the full transcript is produced when the meeting ends."
        )

        # Start loading pyannote in background now so it's ready when meeting ends
        self._app.start_loading_diarizer()
        self._arm_autostop()

    def _set_status(self, message: str) -> None:
        try:
            self._status_label.config(text=message)
        except tk.TclError:
            pass

    # ------------------------------------------------------------------
    # End meeting
    # ------------------------------------------------------------------

    def _on_end_meeting(self) -> None:
        if self._stop_recording():
            self._finalize()

    def _on_end_and_trim(self) -> None:
        """
        Stop, then offer to crop the tail before anything is processed.

        Cancelling the dialog leaves the meeting stopped but unprocessed, with the
        buttons re-enabled — so a mis-click can't silently discard the recording.
        """
        if not self._stop_recording():
            return

        sample_rate = self._app.config_.audio_sample_rate
        audio = self._full_audio
        if audio is None or len(audio) == 0:
            show_error("Nothing Recorded", "The recording contained no audio.")
            self._finalize()
            return

        self._set_status("Scanning for long silences...")
        self.update_idletasks()
        gaps = find_silence_gaps(audio, sample_rate)
        keep_seconds = _ask_trim_options(self, len(audio) / sample_rate, gaps)

        if keep_seconds is None:
            self._return_to_stopped("Trim cancelled — recording is stopped but not processed.")
            return

        self._full_audio = trim_audio(audio, sample_rate, keep_seconds)
        self._finalize()

    # ------------------------------------------------------------------
    # Auto-stop for forgotten recordings
    # ------------------------------------------------------------------

    def _build_autostop_banner(self) -> None:
        """Red warning strip, packed under the header only while counting down.
        The whole strip is clickable, not just its button."""
        self._autostop_banner = tk.Frame(self, bg=AUTO_STOP_BG, pady=18, cursor="hand2")
        self._autostop_label = tk.Label(
            self._autostop_banner, text="",
            font=(FONT_UI, 16, "bold"), bg=AUTO_STOP_BG, fg="#FFFFFF",
            justify=tk.CENTER, cursor="hand2",
        )
        self._autostop_label.pack(padx=16, pady=(0, 10))
        self._autostop_keep_btn = make_filled_button(
            self._autostop_banner, text="Keep going", command=self._on_keep_going,
            bg="#FFFFFF", fg=AUTO_STOP_BG, active_bg="#F5B7B1",
            font=(FONT_UI, 13, "bold"), padx=24, pady=8,
        )
        self._autostop_keep_btn.pack()
        for w in (self._autostop_banner, self._autostop_label):
            w.bind("<Button-1>", lambda e: self._on_keep_going())

    def _arm_autostop(self) -> None:
        """(Re)start the full interval and the once-a-second check."""
        self._autostop_warn_at = time.monotonic() + self.AUTO_STOP_AFTER_S
        self._autostop_deadline = None
        if self._autostop_after_id is None:
            self._autostop_tick()

    def _cancel_autostop(self) -> None:
        if self._autostop_after_id is not None:
            try:
                self.after_cancel(self._autostop_after_id)
            except tk.TclError:
                pass
            self._autostop_after_id = None
        self._autostop_warn_at = None
        self._hide_autostop_warning()

    def _autostop_tick(self) -> None:
        """Polled once a second rather than one 3-hour after(), so the countdown
        can update and elapsed time comes from the monotonic clock."""
        self._autostop_after_id = None
        if not self._recording or self._ending or self._autostop_warn_at is None:
            return
        try:
            now = time.monotonic()
            if self._autostop_deadline is None:
                if now >= self._autostop_warn_at:
                    self._show_autostop_warning(now)
            elif now >= self._autostop_deadline:
                self._auto_stop()
                return
            else:
                self._update_autostop_countdown(now)
                if now - self._autostop_last_beep >= self.AUTO_STOP_BEEP_EVERY_S:
                    self._beep()
                    self._autostop_last_beep = now
            self._autostop_after_id = self.after(1000, self._autostop_tick)
        except tk.TclError:
            pass  # screen destroyed

    def _show_autostop_warning(self, now: float) -> None:
        logger.info("Recording ran %d s without a stop; showing auto-stop warning.",
                    self.AUTO_STOP_AFTER_S)
        self._autostop_deadline = now + self.AUTO_STOP_GRACE_S
        self._update_autostop_countdown(now)
        self._autostop_banner.pack(fill=tk.X, after=self._header)
        self._header.config(bg=AUTO_STOP_BG)
        self._title_label.config(bg=AUTO_STOP_BG)
        self._rec_indicator.config(bg=AUTO_STOP_BG, fg="#FFFFFF")
        self._beep()
        self._autostop_last_beep = now
        self._bring_to_front()

    def _hide_autostop_warning(self) -> None:
        self._autostop_deadline = None
        try:
            self._autostop_banner.pack_forget()
            self._header.config(bg="#2C3E50")
            self._title_label.config(bg="#2C3E50")
            self._rec_indicator.config(bg="#2C3E50")
            if self._recording:
                self._rec_indicator.config(fg="#E74C3C")
        except (tk.TclError, AttributeError):
            pass

    def _update_autostop_countdown(self, now: float) -> None:
        left = max(0, int(round(self._autostop_deadline - now)))
        self._autostop_label.config(
            text=f"Auto-stopping in {left // 60}:{left % 60:02d}.\n"
                 "Click here to keep going and prevent auto-stop."
        )

    def _on_keep_going(self) -> None:
        if self._autostop_deadline is None:
            return
        logger.info("Auto-stop dismissed; timer restarted.")
        self._hide_autostop_warning()
        self._arm_autostop()
        self._set_status("Still recording. Auto-stop timer restarted.")

    def _auto_stop(self) -> None:
        logger.warning("Auto-stopping the recording; opening End & Trim.")
        self._hide_autostop_warning()
        self._bring_to_front()
        self._on_end_and_trim()

    def _beep(self) -> None:
        """Tk's bell() is often silent on Windows; play the system sound async."""
        if sys.platform == "win32":
            try:
                import winsound
                winsound.PlaySound("SystemExclamation", winsound.SND_ALIAS | winsound.SND_ASYNC)
                return
            except Exception:
                pass
        try:
            self.bell()
        except tk.TclError:
            pass

    def _bring_to_front(self) -> None:
        try:
            top = self.winfo_toplevel()
            top.deiconify()
            top.lift()
            top.attributes("-topmost", True)
            top.after(500, lambda: top.attributes("-topmost", False))
        except tk.TclError:
            pass

    def destroy(self) -> None:
        self._cancel_autostop()
        super().destroy()

    def _return_to_stopped(self, message: str) -> None:
        """Leave the meeting stopped but unprocessed, with End re-enabled, so a
        cancelled dialog can never discard the recording. Ending again reuses the
        same audio (AudioRecorder.stop() is idempotent)."""
        self._ending = False
        self._end_btn.enable()
        self._trim_btn.enable()
        self._rec_indicator.config(text="⬤  STOPPED", fg="#5D6D7E")
        self._set_status(message)

    def _stop_recording(self) -> bool:
        """Stop the recorder and capture the audio. False if already stopping."""
        if self._ending:
            return False
        self._ending = True
        self._cancel_autostop()
        self._end_btn.disable()
        self._trim_btn.disable()
        self._rec_indicator.config(text="⬤  STOPPED", fg="#5D6D7E")
        self._set_status("Saving recording...")
        self.update_idletasks()

        self._recording = False
        self._full_audio = self._recorder.stop()
        return True

    def _finalize(self) -> None:
        """
        Hook. Hand the recording to a background job and return to the trainee list, so
        the next meeting can start while this one is still being processed.

        Saving the WAV and the live transcript happens inside the job — a
        90-minute recording is ~170 MB and writing it here stalled the GUI right
        at the moment the user wants to move on.
        """
        # Reserved through the app rather than read straight off disk: a meeting
        # already processing for this trainee has claimed a string but not yet
        # written any file with it.
        meeting_date_str = self._app.reserve_meeting_date_str(self._trainee)

        latest_summary_path = self._trainee.latest_summary()
        previous_summary_text = read_text(latest_summary_path) if latest_summary_path else None
        profile_text = read_text(self._trainee.profile_path) or None

        try:
            num_speakers = int(self._num_speakers_var.get())
        except (ValueError, tk.TclError):
            num_speakers = 2

        keep_transcripts = bool(self._keep_transcripts_var.get())

        # Snapshot the items the advisor ticked off on the Action Items tab. The
        # boxes already reflect anything ticked between meetings (they were
        # pre-checked from the store), so reading them covers both cases.
        resolved_items = [
            f"{item.item_id}: {item.text}" if item.item_id else item.text
            for item, var in self._carried_items
            if var.get()
        ]
        if resolved_items:
            logger.info(
                "Advisor marked %d carried action item(s) as resolved.",
                len(resolved_items),
            )

        # The WAV goes to the temp dir and is deleted on success — it is not
        # user-owned, unlike an imported recording.
        audio_path = (
            self._app.config_.audio_temp_dir
            / f"{meeting_date_str}_{self._trainee.name}.wav"
        )
        trainee = self._trainee
        app = self._app
        meeting_job.start(app.jobs, MeetingJobSpec(
            config=app.config_,
            transcriber=app.transcriber,
            diarizer=app.diarizer,
            trainee=trainee,
            meeting_date_str=meeting_date_str,
            audio=self._full_audio,
            num_speakers=num_speakers,
            keep_transcripts=keep_transcripts,
            resolved_items=resolved_items,
            previous_summary_text=previous_summary_text,
            profile_text=profile_text,
            save_audio_to=audio_path,
            cleanup_audio_path=audio_path,
            # The loader started when recording began; this just waits for it (the
            # load is locked and idempotent). Without it, a meeting shorter than
            # the pyannote load time silently skipped diarization.
            load_diarizer=True,
            on_finished=lambda: app.release_meeting_date_str(trainee, meeting_date_str),
        ))

        # Progress now lives in the job panel at the bottom of the window, which
        # survives this screen being destroyed.
        self._go_back()

    def _go_back(self) -> None:
        """Hook: where Back / finishing goes."""
        self._stop_level_monitor()
        from gui.trainee_detail_screen import TraineeDetailScreen
        self._app.show_screen(TraineeDetailScreen, trainee=self._trainee)


def _ask_trim_options(parent, total_seconds: float, gaps: list) -> Optional[float]:
    """
    Modal: choose how much of the recording to keep. Returns the number of seconds
    to keep, or None if cancelled.

    Candidate cut points come from long silences, because after forgetting to press
    End Meeting you rarely know the exact time the meeting finished — but a pause
    before whatever was overheard next is a reliable marker. Each candidate cuts at
    the START of its gap, so the trailing silence goes too.
    """
    dlg = tk.Toplevel(parent)
    dlg.title("End & Trim")
    dlg.transient(parent.winfo_toplevel())
    dlg.resizable(False, False)
    dlg.configure(bg="white")

    tk.Label(
        dlg, text=f"Recording is {describe_duration(total_seconds)} long.",
        font=(FONT_UI, 12, "bold"), bg="white", fg="#1C2833", anchor="w",
    ).pack(fill=tk.X, padx=18, pady=(16, 2))

    tk.Label(
        dlg,
        text="Keep the whole thing, or cut at a long pause — anything after the cut "
             "(including anything overheard after the meeting ended) is discarded "
             "and never transcribed.",
        font=(FONT_UI, 9), bg="white", fg="#7F8C8D",
        anchor="w", justify="left", wraplength=430,
    ).pack(fill=tk.X, padx=18, pady=(0, 10))

    # Value carried by the radio group: seconds to keep, or -1 for "custom".
    choice = tk.DoubleVar(value=total_seconds)

    def radio(text: str, value: float) -> None:
        tk.Radiobutton(
            dlg, text=text, variable=choice, value=value,
            font=(FONT_UI, 10), bg="white", fg="#1C2833",
            activebackground="white", selectcolor="white",
            anchor="w", justify="left", borderwidth=0, highlightthickness=0,
        ).pack(fill=tk.X, padx=22, pady=1)

    radio(f"Keep everything  ({describe_duration(total_seconds)})", total_seconds)

    # Longest gaps first — the meeting's end is usually the biggest pause — but
    # only those with real audio before them, and capped so the list stays readable.
    candidates = sorted(
        (g for g in gaps if g[0] > 60),
        key=lambda g: (g[1] - g[0]), reverse=True,
    )[:6]
    if candidates:
        tk.Label(
            dlg, text="Long pauses found:", font=(FONT_UI, 9, "bold"),
            bg="white", fg="#5D6D7E", anchor="w",
        ).pack(fill=tk.X, padx=18, pady=(8, 2))
        for start, end in sorted(candidates, key=lambda g: g[0]):
            radio(
                f"Cut at {describe_duration(start)}"
                f"   (pause of {describe_duration(end - start)}"
                f"; discards {describe_duration(total_seconds - start)})",
                start,
            )
    else:
        tk.Label(
            dlg, text="No long pauses found — use a custom length if you need to trim.",
            font=(FONT_UI, 9), bg="white", fg="#7F8C8D", anchor="w",
        ).pack(fill=tk.X, padx=18, pady=(8, 2))

    custom_row = tk.Frame(dlg, bg="white")
    custom_row.pack(fill=tk.X, padx=22, pady=(10, 2))
    tk.Radiobutton(
        custom_row, text="Keep the first", variable=choice, value=-1.0,
        font=(FONT_UI, 10), bg="white", fg="#1C2833",
        activebackground="white", selectcolor="white",
        borderwidth=0, highlightthickness=0,
    ).pack(side=tk.LEFT)
    custom_var = tk.StringVar(value=f"{total_seconds / 60:.0f}")
    tk.Entry(
        custom_row, textvariable=custom_var, width=6,
        font=(FONT_UI, 10), justify="center",
    ).pack(side=tk.LEFT, padx=6)
    tk.Label(
        custom_row, text="minutes", font=(FONT_UI, 10), bg="white", fg="#1C2833",
    ).pack(side=tk.LEFT)

    result: dict[str, Optional[float]] = {"keep": None}

    def on_ok() -> None:
        keep = choice.get()
        if keep == -1.0:
            try:
                minutes = float(custom_var.get())
                if minutes <= 0:
                    raise ValueError
            except ValueError:
                show_error("Invalid Length", f"'{custom_var.get()}' is not a number of minutes.")
                return
            keep = min(minutes * 60.0, total_seconds)
        result["keep"] = keep
        dlg.destroy()

    btns = tk.Frame(dlg, bg="white")
    btns.pack(fill=tk.X, padx=18, pady=(14, 16))
    make_filled_button(
        btns, text="Process", command=on_ok,
        bg="#C0392B", active_bg="#922B21", font=(FONT_UI, 11, "bold"),
        padx=16, pady=6,
    ).pack(side=tk.RIGHT)
    make_filled_button(
        btns, text="Cancel", command=dlg.destroy,
        bg="#95A5A6", active_bg="#7F8C8D", font=(FONT_UI, 11),
        padx=14, pady=6,
    ).pack(side=tk.RIGHT, padx=(0, 8))

    dlg.protocol("WM_DELETE_WINDOW", dlg.destroy)
    dlg.grab_set()
    parent.wait_window(dlg)
    return result["keep"]
