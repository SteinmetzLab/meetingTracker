import threading
import tkinter as tk
from tkinter import font as tkfont

from ai.weekly_outlook import WeeklyOutlookError, run_weekly_outlook
from gui.widgets import (
    FONT_UI,
    ask_string,
    ask_yes_no,
    make_filled_button,
    make_status_bar,
    open_path,
    show_error,
    show_info,
)
from storage.trainee import TraineeExistsError, create_trainee, list_trainees


class TraineeListScreen(tk.Frame):
    """Main screen: shows the list of trainees and allows creating new ones."""

    def __init__(self, parent):
        super().__init__(parent, bg="#F7F8FA")
        self._app = parent
        self._build_ui()
        self._refresh_list()
        # Subscribe to Whisper status updates
        self._app.register_status_callback(self._on_status_update)
        # Show current whisper status immediately
        self._on_status_update(self._app.whisper_status)

    def destroy(self):
        self._app.unregister_status_callback(self._on_status_update)
        super().destroy()

    def _build_ui(self) -> None:
        # Header bar
        header = tk.Frame(self, bg="#2C3E50", pady=20)
        header.pack(fill=tk.X)

        title_font = tkfont.Font(family=FONT_UI, size=22, weight="bold")
        tk.Label(
            header, text="Meeting Tracker", font=title_font,
            bg="#2C3E50", fg="#FFFFFF",
        ).pack()

        tk.Label(
            header,
            text="Select a trainee to view their history or start a meeting.",
            font=(FONT_UI, 11),
            bg="#2C3E50",
            fg="#A9CCE3",
        ).pack(pady=(4, 0))

        # Listbox frame
        list_frame = tk.Frame(self, bg="#F7F8FA", padx=40, pady=16)
        list_frame.pack(fill=tk.BOTH, expand=True)

        scrollbar = tk.Scrollbar(list_frame)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)

        self._listbox = tk.Listbox(
            list_frame,
            font=(FONT_UI, 13),
            selectmode=tk.SINGLE,
            yscrollcommand=scrollbar.set,
            activestyle="none",
            relief=tk.FLAT,
            borderwidth=0,
            highlightthickness=1,
            highlightcolor="#A9CCE3",
            highlightbackground="#D5D8DC",
            bg="#FFFFFF",
            fg="#1C2833",
            selectbackground="#2E86C1",
            selectforeground="#FFFFFF",
        )
        self._listbox.pack(fill=tk.BOTH, expand=True)
        scrollbar.config(command=self._listbox.yview)

        self._listbox.bind("<Double-Button-1>", self._on_select)
        self._listbox.bind("<Return>", self._on_select)

        # Button bar
        btn_frame = tk.Frame(self, bg="#F7F8FA")
        btn_frame.pack(fill=tk.X, padx=40, pady=(0, 16))

        tk.Button(
            btn_frame,
            text="+ New Trainee",
            font=(FONT_UI, 11),
            command=self._on_new_trainee,
            padx=14, pady=7,
            bg="#FFFFFF", fg="#2E86C1",
            relief=tk.FLAT,
            highlightthickness=1,
            highlightbackground="#2E86C1",
            cursor="hand2",
        ).pack(side=tk.LEFT, padx=(0, 8))

        make_filled_button(
            btn_frame, text="Open →", command=self._on_select,
            bg="#2E86C1", active_bg="#1A5276",
            font=(FONT_UI, 11), padx=14, pady=7,
        ).pack(side=tk.LEFT)

        # A meeting that isn't a trainee 1:1 (collaborators, committee, visitors).
        make_filled_button(
            btn_frame, text="One-off Meeting", command=self._on_oneoff_meeting,
            bg="#7D3C98", active_bg="#5B2C6F",
            font=(FONT_UI, 11), padx=14, pady=7,
        ).pack(side=tk.LEFT, padx=(8, 0))

        # Any recording from disk (e.g. a Zoom .m4a), processed as a one-off, with
        # the Claude summary optional.
        tk.Button(
            btn_frame,
            text="Process Audio File…",
            font=(FONT_UI, 11),
            command=self._on_process_audio_file,
            padx=14, pady=7,
            bg="#FFFFFF", fg="#7D3C98",
            relief=tk.FLAT,
            highlightthickness=1,
            highlightbackground="#7D3C98",
            cursor="hand2",
        ).pack(side=tk.LEFT, padx=(8, 0))

        tk.Button(
            btn_frame,
            text="Past One-offs",
            font=(FONT_UI, 11),
            command=self._on_past_oneoffs,
            padx=14, pady=7,
            bg="#FFFFFF", fg="#7D3C98",
            relief=tk.FLAT,
            highlightthickness=1,
            highlightbackground="#7D3C98",
            cursor="hand2",
        ).pack(side=tk.LEFT, padx=(8, 0))

        self._outlook_btn = tk.Button(
            btn_frame,
            text="Weekly Outlook",
            font=(FONT_UI, 11),
            command=self._on_weekly_outlook,
            padx=14, pady=7,
            bg="#FFFFFF", fg="#2E86C1",
            relief=tk.FLAT,
            highlightthickness=1,
            highlightbackground="#2E86C1",
            cursor="hand2",
        )
        self._outlook_btn.pack(side=tk.RIGHT)

        # Status bar
        self._status_bar = make_status_bar(self)
        self._status_bar.pack(fill=tk.X, side=tk.BOTTOM)

    def _refresh_list(self) -> None:
        self._trainees = list_trainees(self._app.config_.trainees_dir)
        self._listbox.delete(0, tk.END)
        for i, t in enumerate(self._trainees):
            if t.is_retired:
                self._listbox.insert(tk.END, f"  (Retired) {t.name}")
                self._listbox.itemconfig(i, foreground="#909497")
            else:
                self._listbox.insert(tk.END, f"  {t.name}")

    def _on_select(self, event=None) -> None:
        selection = self._listbox.curselection()
        if not selection:
            return
        trainee = self._trainees[selection[0]]
        from gui.trainee_detail_screen import TraineeDetailScreen
        self._app.show_screen(TraineeDetailScreen, trainee=trainee)

    def _on_oneoff_meeting(self) -> None:
        if not self._whisper_ok():
            return
        from gui.oneoff_meeting_screen import OneOffMeetingScreen
        self._app.show_screen(OneOffMeetingScreen)

    def _on_process_audio_file(self) -> None:
        if not self._whisper_ok():
            return
        from gui.oneoff_meeting_screen import process_audio_file
        details = process_audio_file(self._app, self)
        if details is not None:
            what = "summary" if details.generate_summary else "transcript only"
            self._on_status_update(f"Queued '{details.name}' ({what}); see the panel below.")

    def _whisper_ok(self) -> bool:
        # Same gate as Start Meeting: a job that starts before Whisper is loaded
        # would summarize an empty transcript.
        if self._app.whisper_error:
            show_error(
                "Whisper Error",
                f"The transcription model failed to load:\n\n{self._app.whisper_error}\n\n"
                "Check your Python environment and try restarting the app.",
            )
            return False
        if not self._app.whisper_ready:
            show_info(
                "Please Wait",
                "The Whisper transcription model is still loading.\n"
                "Please wait a few seconds and try again.",
            )
            return False
        return True

    def _on_past_oneoffs(self) -> None:
        from gui.oneoff_list_screen import OneOffListScreen
        self._app.show_screen(OneOffListScreen)

    def _on_new_trainee(self) -> None:
        name = ask_string("New Trainee", "Enter trainee name:")
        if not name or not name.strip():
            return
        try:
            trainee = create_trainee(self._app.config_.trainees_dir, name.strip())
            self._refresh_list()
            # Auto-navigate to the new trainee's detail screen
            from gui.trainee_detail_screen import TraineeDetailScreen
            self._app.show_screen(TraineeDetailScreen, trainee=trainee)
        except TraineeExistsError as e:
            show_error("Trainee Exists", str(e))
        except ValueError as e:
            show_error("Invalid Name", str(e))

    def _on_weekly_outlook(self) -> None:
        if not ask_yes_no(
            "Weekly Outlook",
            "Generate the weekly outlook across all trainees and email it to "
            f"{self._app.config_.supervisor_email or 'the supervisor'}?\n\n"
            "This sends every trainee's latest summary to Claude and may take a minute.",
        ):
            return
        self._outlook_btn.config(state=tk.DISABLED)
        self._on_status_update("Generating weekly outlook...")
        threading.Thread(
            target=self._run_outlook_worker,
            daemon=True,
            name="WeeklyOutlook",
        ).start()

    def _run_outlook_worker(self) -> None:
        config = self._app.config_
        try:
            out_path = run_weekly_outlook(
                config,
                on_progress=lambda m: self._app.call_soon(self._on_status_update, m),
            )
            self._app.call_soon(self._on_outlook_done, out_path)
        except WeeklyOutlookError as e:
            self._app.call_soon(self._on_outlook_error, str(e))
        except Exception as e:
            self._app.call_soon(self._on_outlook_error, str(e))

    def _on_outlook_done(self, out_path) -> None:
        if not self.winfo_exists():
            return
        self._outlook_btn.config(state=tk.NORMAL)
        self._on_status_update(f"Weekly outlook saved: {out_path.name}")
        show_info(
            "Weekly Outlook",
            f"Weekly outlook generated and emailed.\n\nSaved to:\n{out_path}",
        )
        open_path(out_path)

    def _on_outlook_error(self, error: str) -> None:
        if not self.winfo_exists():
            return
        self._outlook_btn.config(state=tk.NORMAL)
        self._on_status_update("Weekly outlook failed.")
        show_error("Weekly Outlook Failed", error)

    def _on_status_update(self, message: str) -> None:
        try:
            self._status_bar.config(text=f"  {message}")
        except tk.TclError:
            pass
