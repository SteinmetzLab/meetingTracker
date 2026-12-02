import logging
import tkinter as tk
from datetime import date
from pathlib import Path
from tkinter import filedialog
from tkinter import font as tkfont
from tkinter import ttk

from gui.action_items import build_checklist
from gui.widgets import FONT_UI, ask_yes_no, make_filled_button, make_scrolled_text, make_status_bar, open_path, render_markdown, show_error, show_info, make_link_button
from processing import meeting_job
from processing.meeting_job import MeetingJobSpec
from storage.file_io import build_pre_meeting_brief, read_text
from storage.resolved_items import ResolvedItemStore
from storage.trainee import Trainee

logger = logging.getLogger(__name__)

# Audio file types offered when picking a recording to process.
_AUDIO_FILETYPES = [
    ("Audio files", "*.wav *.flac *.ogg *.mp3 *.m4a *.aac"),
    ("All files", "*.*"),
]


class TraineeDetailScreen(tk.Frame):
    """
    Shows pre-meeting brief and last summary for a trainee.
    Provides access to Edit Profile and Start Meeting.
    """

    def __init__(self, parent, trainee: Trainee):
        super().__init__(parent, bg="#F7F8FA")
        self._app = parent
        self._trainee = trainee
        self._build_ui()
        self._load_content()
        self._app.register_status_callback(self._on_status_update)
        self._on_status_update(self._app.whisper_status)

    def destroy(self):
        self._app.unregister_status_callback(self._on_status_update)
        super().destroy()

    def _build_ui(self) -> None:
        # Header bar
        header = tk.Frame(self, bg="#2C3E50", pady=14)
        header.pack(fill=tk.X)

        make_link_button(
            header, text="← Back", command=self._go_back,
            bg="#2C3E50", fg="#A9CCE3", active_bg="#1A252F", font=(FONT_UI, 11),
        ).pack(side=tk.LEFT, padx=14)

        title_font = tkfont.Font(family=FONT_UI, size=16, weight="bold")
        tk.Label(
            header, text=self._trainee.name, font=title_font,
            bg="#2C3E50", fg="#FFFFFF",
        ).pack(side=tk.LEFT, padx=4)

        if self._trainee.is_retired:
            tk.Label(
                header, text="(Retired)",
                font=tkfont.Font(family=FONT_UI, size=12, slant="italic"),
                bg="#2C3E50", fg="#AEB6BF",
            ).pack(side=tk.LEFT, padx=4)

        # Notebook (tabs)
        self._notebook = ttk.Notebook(self)
        self._notebook.pack(fill=tk.BOTH, expand=True, padx=16, pady=10)

        # Tab 1: Pre-Meeting Brief
        brief_frame = tk.Frame(self._notebook, bg="white")
        self._notebook.add(brief_frame, text="  Pre-Meeting Brief  ")
        self._brief_text = make_scrolled_text(
            brief_frame, bg="white", fg="#1C2833", font=(FONT_UI, 11)
        )
        self._brief_text.pack(fill=tk.BOTH, expand=True, padx=8, pady=8)

        # Tab 2: Action Items — tickable between meetings. Ticks persist to the
        # trainee's resolved_items.json immediately, so they survive closing the
        # app and arrive pre-ticked on the meeting screen.
        self._action_items_frame = tk.Frame(self._notebook, bg="white")
        self._notebook.add(self._action_items_frame, text="  Action Items  ")

        # Tab 3: Last Summary
        summary_frame = tk.Frame(self._notebook, bg="white")
        self._notebook.add(summary_frame, text="  Last Summary  ")
        self._summary_text = make_scrolled_text(
            summary_frame, bg="white", fg="#1C2833", font=(FONT_UI, 11)
        )
        self._summary_text.pack(fill=tk.BOTH, expand=True, padx=8, pady=8)

        # Bottom action bar
        action_bar = tk.Frame(self, bg="#F7F8FA", pady=12)
        action_bar.pack(fill=tk.X, padx=16)

        tk.Button(
            action_bar, text="Edit Profile",
            font=(FONT_UI, 11), command=self._on_edit_profile,
            padx=14, pady=7,
            bg="#FFFFFF", fg="#2E86C1",
            relief=tk.FLAT,
            highlightthickness=1,
            highlightbackground="#2E86C1",
            cursor="hand2",
        ).pack(side=tk.LEFT, padx=(0, 8))

        retire_label = "Reactivate" if self._trainee.is_retired else "Mark Retired"
        tk.Button(
            action_bar, text=retire_label,
            font=(FONT_UI, 11), command=self._on_toggle_retired,
            padx=14, pady=7,
            bg="#FFFFFF", fg="#7F8C8D",
            relief=tk.FLAT,
            highlightthickness=1,
            highlightbackground="#B2BABB",
            cursor="hand2",
        ).pack(side=tk.LEFT, padx=(0, 8))

        self._process_btn = tk.Button(
            action_bar, text="Process Recording…",
            font=(FONT_UI, 11), command=self._on_process_recording,
            padx=14, pady=7,
            bg="#FFFFFF", fg="#2E86C1",
            relief=tk.FLAT,
            highlightthickness=1,
            highlightbackground="#2E86C1",
            cursor="hand2",
        )
        self._process_btn.pack(side=tk.LEFT, padx=(0, 8))

        make_filled_button(
            action_bar, text="Start Meeting", command=self._on_start_meeting,
            bg="#1E8449", active_bg="#145A32",
            font=(FONT_UI, 12, "bold"), padx=18, pady=8,
        ).pack(side=tk.RIGHT)

        # Status bar
        self._status_bar = make_status_bar(self)
        self._status_bar.pack(fill=tk.X, side=tk.BOTTOM)

    def _load_content(self) -> None:
        """Populate both text tabs from disk."""
        latest = self._trainee.latest_summary()
        summary_text = read_text(latest) if latest else ""

        # Notes file (optional, between-meeting notes)
        notes_path = self._trainee.folder / "notes.md"
        notes_text = read_text(notes_path)

        # Pre-meeting brief
        brief = build_pre_meeting_brief(summary_text, notes_text)
        render_markdown(self._brief_text, brief, font=(FONT_UI, 11))

        # Action items checklist — rebuilt from scratch so it reflects the latest
        # summary after a meeting finishes processing.
        for child in self._action_items_frame.winfo_children():
            child.destroy()
        build_checklist(
            self._action_items_frame, self._trainee, summary_text,
            ResolvedItemStore(self._trainee),
            hint="Tick items off as they get done — saved straight away, and carried "
                 "into the next meeting so they drop out of the summary's "
                 "carried-forward list.",
            on_toggle=lambda: self._on_status_update("Action items saved."),
        )

        # Last summary
        if summary_text:
            summary_label = f"**Last summary:** {latest.name}\n\n{summary_text}"
        else:
            summary_label = "(No previous meeting summary found.)"
        render_markdown(self._summary_text, summary_label, font=(FONT_UI, 11))

    def _go_back(self) -> None:
        from gui.trainee_list_screen import TraineeListScreen
        self._app.show_screen(TraineeListScreen)

    def _on_toggle_retired(self) -> None:
        retiring = not self._trainee.is_retired
        if retiring:
            msg = (
                f"Mark {self._trainee.name} as retired?\n\n"
                "They stay in the trainee list and meetings can still be run, but "
                "they are greyed out, sorted to the bottom, and excluded from the "
                "weekly outlook."
            )
        else:
            msg = f"Reactivate {self._trainee.name}? They will be included in the weekly outlook again."
        if not ask_yes_no("Retire Trainee" if retiring else "Reactivate Trainee", msg):
            return
        self._trainee.set_retired(retiring)
        # Rebuild the screen so the header badge and button label refresh.
        self._app.show_screen(TraineeDetailScreen, trainee=self._trainee)

    def _on_edit_profile(self) -> None:
        profile = self._trainee.profile_path
        if not profile.exists():
            show_error("Profile Missing", f"Profile file not found:\n{profile}")
            return
        open_path(profile)

    def _on_start_meeting(self) -> None:
        if self._app.whisper_error:
            show_error(
                "Whisper Error",
                f"The transcription model failed to load:\n\n{self._app.whisper_error}\n\n"
                "Check your Python environment and try restarting the app.",
            )
            return
        if not self._app.whisper_ready:
            show_info(
                "Please Wait",
                "The Whisper transcription model is still loading.\n"
                "Please wait a few seconds and try again.",
            )
            return

        from gui.meeting_screen import MeetingScreen
        self._app.show_screen(MeetingScreen, trainee=self._trainee)

    # ------------------------------------------------------------------
    # Process an existing recording (no live meeting)
    # ------------------------------------------------------------------

    def _on_process_recording(self) -> None:
        """Pick an audio file and run it through the same diarize → summarize →
        email pipeline as a live meeting. Useful for recordings made outside the
        app, or audio rescued by killing the app mid-processing."""
        if self._app.whisper_error:
            show_error(
                "Whisper Error",
                f"The transcription model failed to load:\n\n{self._app.whisper_error}\n\n"
                "Check your Python environment and try restarting the app.",
            )
            return
        if not self._app.whisper_ready:
            show_info(
                "Please Wait",
                "The Whisper transcription model is still loading.\n"
                "Please wait a few seconds and try again.",
            )
            return

        audio_path = filedialog.askopenfilename(
            title=f"Select a recording for {self._trainee.name}",
            filetypes=_AUDIO_FILETYPES,
        )
        if not audio_path:
            return

        opts = _ask_recording_options(self, date.today().isoformat())
        if opts is None:
            return

        try:
            date.fromisoformat(opts["date"])
        except ValueError:
            show_error("Invalid Date", f"'{opts['date']}' is not a valid date. Use YYYY-MM-DD.")
            return
        try:
            num_speakers = int(opts["num_speakers"])
            if num_speakers < 1:
                raise ValueError
        except ValueError:
            show_error(
                "Invalid Speaker Count",
                f"'{opts['num_speakers']}' is not a valid number of speakers.",
            )
            return

        if not ask_yes_no(
            "Process Recording",
            f"Process this recording as a meeting with {self._trainee.name} on {opts['date']}?\n\n"
            f"{Path(audio_path).name}\n\n"
            "It will be diarized, transcribed, summarized by Claude, and emailed — "
            "just like a live meeting. Your original audio file is left untouched.",
        ):
            return

        # Runs as a background job like a live meeting, so the user can navigate
        # away (or hold another meeting) while it processes. Decoding the WAV and
        # loading pyannote both happen inside the job.
        app = self._app
        trainee = self._trainee
        meeting_date_str = app.reserve_meeting_date_str(trainee, base=opts["date"])
        latest = trainee.latest_summary()

        meeting_job.start(app.jobs, MeetingJobSpec(
            config=app.config_,
            transcriber=app.transcriber,
            diarizer=app.diarizer,
            trainee=trainee,
            meeting_date_str=meeting_date_str,
            audio_source_path=Path(audio_path),
            num_speakers=num_speakers,
            keep_transcripts=opts["keep_transcripts"],
            previous_summary_text=read_text(latest) if latest else None,
            profile_text=read_text(trainee.profile_path) or None,
            # Both None: the user's source file is never written over or deleted.
            save_audio_to=None,
            cleanup_audio_path=None,
            load_diarizer=True,
            on_finished=lambda: app.release_meeting_date_str(trainee, meeting_date_str),
        ))
        self._on_status_update(f"Processing {Path(audio_path).name} in the background.")

    def _on_status_update(self, message: str) -> None:
        try:
            self._status_bar.config(text=f"  {message}")
        except tk.TclError:
            pass


def _ask_recording_options(parent, default_date: str):
    """
    Modal dialog collecting the meeting date, speaker count, and whether to keep
    transcript files for an imported recording. Returns a dict with keys
    {"date", "num_speakers", "keep_transcripts"}, or None if cancelled.
    """
    dlg = tk.Toplevel(parent)
    dlg.title("Process Recording")
    dlg.transient(parent.winfo_toplevel())
    dlg.resizable(False, False)
    dlg.configure(bg="#F7F8FA", padx=18, pady=16)

    result = {"value": None}
    # Explicit colors: macOS dark mode would otherwise draw white text here.
    fg = "#1C2833"
    field = dict(bg="#FFFFFF", fg=fg, insertbackground=fg)

    tk.Label(
        dlg, text="Meeting date (YYYY-MM-DD):", bg="#F7F8FA", fg=fg, font=(FONT_UI, 11)
    ).grid(row=0, column=0, sticky="w", pady=(0, 4))
    date_var = tk.StringVar(value=default_date)
    date_entry = tk.Entry(dlg, textvariable=date_var, font=(FONT_UI, 11), width=16, **field)
    date_entry.grid(row=0, column=1, sticky="w", padx=(8, 0), pady=(0, 4))

    tk.Label(
        dlg, text="Number of speakers:", bg="#F7F8FA", fg=fg, font=(FONT_UI, 11)
    ).grid(row=1, column=0, sticky="w", pady=4)
    spk_var = tk.StringVar(value="2")
    tk.Entry(
        dlg, textvariable=spk_var, font=(FONT_UI, 11), width=4, justify="center", **field
    ).grid(row=1, column=1, sticky="w", padx=(8, 0), pady=4)

    # On by default: transcripts are kept and attached to the summary email.
    keep_var = tk.BooleanVar(value=True)
    tk.Checkbutton(
        dlg, text="Keep & send transcript", variable=keep_var,
        bg="#F7F8FA", fg=fg, font=(FONT_UI, 11), activebackground="#F7F8FA",
        activeforeground=fg, selectcolor="#FFFFFF",
    ).grid(row=2, column=0, columnspan=2, sticky="w", pady=(6, 12))

    btn_row = tk.Frame(dlg, bg="#F7F8FA")
    btn_row.grid(row=3, column=0, columnspan=2, sticky="e")

    def on_ok():
        result["value"] = {
            "date": date_var.get().strip(),
            "num_speakers": spk_var.get().strip(),
            "keep_transcripts": bool(keep_var.get()),
        }
        dlg.destroy()

    def on_cancel():
        dlg.destroy()

    tk.Button(
        btn_row, text="Cancel", font=(FONT_UI, 11), command=on_cancel,
        padx=12, pady=5,
    ).pack(side=tk.RIGHT, padx=(8, 0))
    make_filled_button(
        btn_row, text="Process", command=on_ok,
        bg="#1E8449", active_bg="#145A32",
        font=(FONT_UI, 11, "bold"), padx=16, pady=6,
    ).pack(side=tk.RIGHT)

    dlg.bind("<Return>", lambda e: on_ok())
    dlg.bind("<Escape>", lambda e: on_cancel())
    date_entry.focus_set()
    dlg.grab_set()
    parent.wait_window(dlg)
    return result["value"]
