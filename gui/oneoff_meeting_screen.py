"""
One-off meeting screen: record a meeting that is not a trainee 1:1 and run it
through the same diarize -> transcribe -> Claude -> email pipeline.

Inherits the mic check, recording and End & Trim flow from MeetingScreen and
overrides its hooks. The meeting details (name, attendees, emails, speaker count,
context files, notes) are edited in a dialog that can be opened at any time:
it pops up when the screen opens (dismissable with "Later"), is available from the
header and the Meeting Details tab while recording, and is shown once more, as a
confirmation, when the meeting ends. Cancelling that last one leaves the meeting
stopped but unprocessed, like cancelling End & Trim.
"""
import dataclasses
import logging
import tkinter as tk
from datetime import date, datetime
from pathlib import Path
from tkinter import filedialog, ttk
from typing import Optional

from gui.meeting_screen import MeetingScreen
from gui.widgets import FONT_UI, make_filled_button, make_scrolled_text, render_markdown, show_error, make_link_button
from processing import meeting_job
from processing.meeting_job import MeetingJobSpec
from storage.context_docs import FILETYPES as CONTEXT_FILETYPES
from storage.context_docs import unsupported_reason
from storage.oneoff import OneOffDetails, create_oneoff_meeting, parse_emails, split_list

logger = logging.getLogger(__name__)

_AUDIO_FILETYPES = [
    ("Audio files", "*.wav *.flac *.ogg *.mp3 *.m4a *.aac"),
    ("All files", "*.*"),
]


class OneOffMeetingScreen(MeetingScreen):

    def __init__(self, parent):
        # Set before the base constructor, which builds the UI through the hooks.
        self._details = OneOffDetails.new()
        super().__init__(parent, trainee=None)
        self.after(250, self._ask_initial_details)

    # ------------------------------------------------------------------
    # Hooks
    # ------------------------------------------------------------------

    def _header_title(self, today: str) -> str:
        return f"One-off: {self._details.name}"

    def _build_header_extras(self, header: tk.Frame) -> None:
        make_link_button(
            header, text="Meeting Details…", command=self._edit_details,
            bg="#2C3E50", fg="#A9CCE3", active_bg="#1A252F", font=(FONT_UI, 11),
        ).pack(side=tk.RIGHT, padx=(0, 8))

    def _build_mic_check_extras(self, parent: tk.Frame) -> None:
        make_link_button(
            parent, text="…or process an existing recording instead",
            command=self._on_process_existing,
            bg="#1A2332", fg="#5DADE2", active_bg="#2C3E50", font=(FONT_UI, 10),
        ).pack(pady=(14, 0))

    def _build_reference_tabs(self, notebook: ttk.Notebook) -> None:
        tab = tk.Frame(notebook, bg="white")
        notebook.add(tab, text="  Meeting Details  ")
        make_filled_button(
            tab, text="Edit Details…", command=self._edit_details,
            bg="#2E86C1", active_bg="#1A5276", font=(FONT_UI, 10), padx=12, pady=5,
        ).pack(anchor="ne", padx=8, pady=(8, 0))
        self._details_text = make_scrolled_text(
            tab, bg="white", fg="#1C2833", font=(FONT_UI, 11)
        )
        self._details_text.pack(fill=tk.BOTH, expand=True, padx=8, pady=8)

    def _build_bottom_options(self, bottom: tk.Frame) -> None:
        tk.Label(
            bottom,
            text="Speakers, recipients and context files are set in Meeting Details.",
            font=(FONT_UI, 10), bg="#2C3E50", fg="#A9B7C6",
        ).pack(side=tk.LEFT, padx=16)

    def _populate_reference_tabs(self) -> None:
        self._refresh_details_view()

    def _finalize(self) -> None:
        details = ask_oneoff_details(
            self, self._details, final=True,
            supervisor_email=self._app.config_.supervisor_email,
        )
        if details is None:
            self._return_to_stopped(
                "Details cancelled: recording is stopped but not processed. "
                "Press End Meeting to try again."
            )
            return
        self._set_details(details)
        self._start_job(audio=self._full_audio)

    def _go_back(self) -> None:
        self._stop_level_monitor()
        from gui.trainee_list_screen import TraineeListScreen
        self._app.show_screen(TraineeListScreen)

    # ------------------------------------------------------------------
    # Details
    # ------------------------------------------------------------------

    def _ask_initial_details(self) -> None:
        if not self.winfo_exists() or self._recording or self._ending:
            return
        self._edit_details()

    def _edit_details(self) -> None:
        details = ask_oneoff_details(
            self, self._details, final=False,
            supervisor_email=self._app.config_.supervisor_email,
        )
        if details is not None:
            self._set_details(details)

    def _set_details(self, details: OneOffDetails) -> None:
        self._details = details
        try:
            self._title_label.config(text=self._header_title(""))
        except tk.TclError:
            pass
        self._refresh_details_view()

    def _refresh_details_view(self) -> None:
        if not hasattr(self, "_details_text"):
            return
        render_markdown(self._details_text, details_markdown(self._details), font=(FONT_UI, 11))

    # ------------------------------------------------------------------
    # Hand-off
    # ------------------------------------------------------------------

    def _on_process_existing(self) -> None:
        """Run an existing audio file through the one-off pipeline (no recording)."""
        details = process_audio_file(self._app, self, self._details)
        if details is not None:
            self._go_back()

    def _start_job(self, audio=None, audio_source_path: Optional[Path] = None) -> None:
        if start_oneoff_job(self._app, self._details, audio, audio_source_path):
            self._go_back()
        elif audio is not None:
            self._return_to_stopped("Could not create the meeting folder; not processed.")


def process_audio_file(app, parent, details: Optional[OneOffDetails] = None) -> Optional[OneOffDetails]:
    """
    Pick an audio file, confirm its one-off details, and queue it. Shared by the
    trainee list's "Process Audio File…" and the one-off screen's "…or process an
    existing recording instead". Returns the details used, or None if cancelled.
    The user's file is never deleted.
    """
    path = filedialog.askopenfilename(
        parent=parent,
        title="Select a recording to process",
        filetypes=_AUDIO_FILETYPES,
    )
    if not path:
        return None
    details = details or OneOffDetails.new()
    if details.name == details.default_name:
        # Anchor the default name and date on when the file was recorded.
        when = datetime.fromtimestamp(Path(path).stat().st_mtime)
        fresh = OneOffDetails.new(when)
        details = dataclasses.replace(
            details, name=fresh.name, default_name=fresh.name,
            date=fresh.date, started_at=fresh.started_at,
        )
    details = ask_oneoff_details(
        parent, details, final=True,
        supervisor_email=app.config_.supervisor_email,
        title=f"Process {Path(path).name}",
        importing=True,
    )
    if details is None:
        return None
    if not start_oneoff_job(app, details, audio_source_path=Path(path)):
        return None
    return details


def start_oneoff_job(app, details: OneOffDetails, audio=None,
                     audio_source_path: Optional[Path] = None) -> bool:
    """Create the meeting folder and queue the job. False if the folder could not
    be created (already reported to the user)."""
    config = app.config_
    try:
        meeting = create_oneoff_meeting(config.oneoff_dir, details)
    except Exception as e:
        logger.exception("Could not create one-off meeting folder.")
        show_error("Cannot Save Meeting", f"Could not create the meeting folder:\n{e}")
        return False
    logger.info("One-off meeting '%s' -> %s (summary: %s)",
                meeting.name, meeting.folder, details.generate_summary)

    live = audio is not None
    audio_path = (
        config.audio_temp_dir / f"{meeting.folder.name}.wav" if live else None
    )
    meeting_job.start(app.jobs, MeetingJobSpec(
        config=config,
        transcriber=app.transcriber,
        diarizer=app.diarizer,
        trainee=meeting,
        meeting_date_str=details.date,
        audio=audio,
        audio_source_path=audio_source_path,
        num_speakers=details.num_speakers,
        # Transcript-only runs exist to produce the transcript, so always keep it.
        keep_transcripts=details.send_transcript or not details.generate_summary,
        save_audio_to=audio_path,
        cleanup_audio_path=audio_path,   # None for an imported file: never deleted
        load_diarizer=True,
    ))
    return True


def details_markdown(d: OneOffDetails) -> str:
    speakers = str(d.num_speakers) if d.num_speakers else "auto-detect"
    files = "\n".join(f"- {Path(p).name}" for p in d.context_files) or "(none)"
    return (
        f"# {d.name}\n\n"
        f"**Date:** {d.date}\n\n"
        f"**Attendees:** {', '.join(d.attendees) or '(not entered)'}\n\n"
        f"**Email to:** {', '.join(d.emails) or '(no attendee emails; you still get a copy)'}\n\n"
        f"**Speakers:** {speakers}\n\n"
        f"**Claude summary:** {'yes' if d.generate_summary else 'no (transcript only, nothing emailed)'}\n\n"
        f"**Send transcript:** {'yes' if d.send_transcript else 'no'}\n\n"
        f"**Context files:**\n{files}\n\n"
        f"**Notes for Claude:**\n\n{d.notes.strip() or '(none)'}\n"
    )


def ask_oneoff_details(
    parent,
    details: OneOffDetails,
    final: bool,
    supervisor_email: str = "",
    title: str = "",
    importing: bool = False,
) -> Optional[OneOffDetails]:
    """
    Modal editor for a one-off meeting's details. Returns the updated details, or
    None if cancelled ("Later" / "Cancel" / closing the window).

    final=False: editing before or during the meeting ("Save" / "Later").
    final=True:  confirmation at the end ("Process" / "Cancel").
    importing=True: processing a file from disk, so the intro line says so.
    """
    # Every color is explicit: in macOS dark mode, Tk widgets without one inherit
    # white text, which vanishes on this light dialog.
    bg, fg = "#F7F8FA", "#1C2833"
    field_colors = dict(bg="#FFFFFF", fg=fg, insertbackground=fg,
                        highlightthickness=1, highlightbackground="#D5D8DC",
                        highlightcolor="#2E86C1", relief=tk.FLAT)
    dlg = tk.Toplevel(parent)
    dlg.title(title or ("Confirm Meeting Details" if final else "Meeting Details"))
    dlg.transient(parent.winfo_toplevel())
    dlg.resizable(True, False)
    dlg.configure(bg=bg, padx=18, pady=14)
    dlg.columnconfigure(1, weight=1)

    result: dict = {"value": None}
    row = 0

    def label(text: str, hint: str = "") -> None:
        nonlocal row
        tk.Label(dlg, text=text, bg=bg, fg=fg, font=(FONT_UI, 11), anchor="w").grid(
            row=row, column=0, sticky="nw", pady=(6, 0), padx=(0, 10)
        )
        if hint:
            tk.Label(
                dlg, text=hint, bg=bg, fg="#7F8C8D", font=(FONT_UI, 9),
                anchor="w", justify="left", wraplength=420,
            ).grid(row=row + 1, column=1, sticky="w")

    if final:
        intro = (
            "Check the details, then Process. Your audio file is not modified or deleted."
            if importing else
            "Check the details, then Process. Cancel keeps the recording "
            "stopped but unprocessed."
        )
        tk.Label(
            dlg, text=intro,
            bg=bg, fg="#5D6D7E", font=(FONT_UI, 10), anchor="w",
        ).grid(row=row, column=0, columnspan=2, sticky="w", pady=(0, 6))
        row += 1

    label("Meeting name:")
    name_var = tk.StringVar(value=details.name)
    name_entry = tk.Entry(dlg, textvariable=name_var, font=(FONT_UI, 11), width=48, **field_colors)
    name_entry.grid(row=row, column=1, sticky="we", pady=(6, 0))
    row += 1

    label("Date (YYYY-MM-DD):")
    date_var = tk.StringVar(value=details.date)
    tk.Entry(dlg, textvariable=date_var, font=(FONT_UI, 11), width=14, **field_colors).grid(
        row=row, column=1, sticky="w", pady=(6, 0)
    )
    row += 1

    label("Attendee names:", "Comma separated. Everyone present, including you. "
                             "Claude uses these to name speakers.")
    attendees_var = tk.StringVar(value=", ".join(details.attendees))
    tk.Entry(dlg, textvariable=attendees_var, font=(FONT_UI, 11), width=48, **field_colors).grid(
        row=row, column=1, sticky="we", pady=(6, 0)
    )
    row += 2

    copy_note = f" You ({supervisor_email}) always get a copy." if supervisor_email else ""
    label("Attendee emails:", "Comma separated. The summary is emailed to all of them." + copy_note)
    emails_var = tk.StringVar(value=", ".join(details.emails))
    tk.Entry(dlg, textvariable=emails_var, font=(FONT_UI, 11), width=48, **field_colors).grid(
        row=row, column=1, sticky="we", pady=(6, 0)
    )
    row += 2

    label("Number of speakers:", "Blank = auto-detect. Fills in from the attendee "
                                 "count until you type here.")
    spk_var = tk.StringVar(value=str(details.num_speakers or ""))
    spk_entry = tk.Entry(dlg, textvariable=spk_var, font=(FONT_UI, 11), width=4, **field_colors, justify="center")
    spk_entry.grid(row=row, column=1, sticky="w", pady=(6, 0))
    row += 2

    # Track the attendee count until the user puts a different value in the
    # speaker box themselves (tabbing through it doesn't count).
    auto = {"last": None if details.num_speakers is not None else spk_var.get()}

    def on_attendees_changed(*_):
        if auto["last"] is None or spk_var.get().strip() != auto["last"]:
            auto["last"] = None   # the user took over; stop tracking
            return
        n = len(split_list(attendees_var.get()))
        auto["last"] = str(n) if n >= 2 else ""
        spk_var.set(auto["last"])
    attendees_var.trace_add("write", on_attendees_changed)

    label("Context files:", "Sent to Claude with the transcript. PDFs are attached "
                            "as-is (figures included); .docx and text files are "
                            "converted to text.")
    files_frame = tk.Frame(dlg, bg=bg)
    files_frame.grid(row=row, column=1, sticky="we", pady=(6, 0))
    files_list = tk.Listbox(
        files_frame, height=3, font=(FONT_UI, 10), activestyle="none",
        selectbackground="#2E86C1", selectforeground="#FFFFFF",
        **{k: v for k, v in field_colors.items() if k != "insertbackground"},  # no cursor
    )
    files_list.pack(side=tk.LEFT, fill=tk.X, expand=True)
    context_files = list(details.context_files)
    for p in context_files:
        files_list.insert(tk.END, Path(p).name)
    fbtns = tk.Frame(files_frame, bg=bg)
    fbtns.pack(side=tk.LEFT, padx=(6, 0))

    def add_files():
        paths = filedialog.askopenfilenames(
            parent=dlg, title="Select context files", filetypes=CONTEXT_FILETYPES,
        )
        for p in paths:
            if p not in context_files:
                context_files.append(p)
                files_list.insert(tk.END, Path(p).name)

    def remove_file():
        for i in reversed(files_list.curselection()):
            files_list.delete(i)
            del context_files[i]

    tk.Button(fbtns, text="Add…", font=(FONT_UI, 10), command=add_files).pack(fill=tk.X)
    tk.Button(fbtns, text="Remove", font=(FONT_UI, 10), command=remove_file).pack(fill=tk.X, pady=(4, 0))
    row += 2

    label("Notes for Claude:", "Optional: purpose, agenda, who people are, anything "
                               "that helps the summary.")
    notes_text = tk.Text(dlg, height=4, width=48, font=(FONT_UI, 11), wrap=tk.WORD, **field_colors)
    notes_text.insert("1.0", details.notes)
    notes_text.grid(row=row, column=1, sticky="we", pady=(6, 0))
    row += 2

    check_colors = dict(bg=bg, fg=fg, font=(FONT_UI, 11), activebackground=bg,
                        activeforeground=fg, selectcolor="#FFFFFF")
    summary_var = tk.BooleanVar(value=details.generate_summary)
    send_var = tk.BooleanVar(value=details.send_transcript)
    tk.Checkbutton(
        dlg, text="Generate a summary with Claude and email it", variable=summary_var,
        **check_colors,
    ).grid(row=row, column=1, sticky="w", pady=(8, 0))
    row += 1
    send_check = tk.Checkbutton(
        dlg, text="Send transcript with the summary", variable=send_var, **check_colors,
    )
    send_check.grid(row=row, column=1, sticky="w", padx=(20, 0))
    row += 1
    tk.Label(
        dlg, text="Unchecked: transcript only. No Claude call and no email; speakers "
                  "stay as Speaker 1, Speaker 2, ...",
        bg=bg, fg="#7F8C8D", font=(FONT_UI, 9), anchor="w", justify="left", wraplength=420,
    ).grid(row=row, column=1, sticky="w")
    row += 1

    def on_summary_toggled(*_):
        send_check.config(state=tk.NORMAL if summary_var.get() else tk.DISABLED)
    summary_var.trace_add("write", on_summary_toggled)
    on_summary_toggled()

    def collect() -> Optional[OneOffDetails]:
        name = name_var.get().strip()
        if not name:
            show_error("Missing Name", "Please enter a meeting name.")
            return None
        date_str = date_var.get().strip()
        try:
            date.fromisoformat(date_str)
        except ValueError:
            show_error("Invalid Date", f"'{date_str}' is not a valid date. Use YYYY-MM-DD.")
            return None
        spk_raw = spk_var.get().strip()
        num_speakers = None
        if spk_raw:
            try:
                num_speakers = int(spk_raw)
                if not 1 <= num_speakers <= 20:
                    raise ValueError
            except ValueError:
                show_error("Invalid Speaker Count",
                           f"'{spk_raw}' is not a number of speakers (1–20), or leave it blank.")
                return None
        emails, bad = parse_emails(emails_var.get())
        if bad:
            show_error("Invalid Email", "These don't look like email addresses:\n\n" + "\n".join(bad))
            return None
        problems = [f"{Path(p).name}: {r}" for p in context_files if (r := unsupported_reason(Path(p)))]
        if problems:
            show_error("Context File Problem", "\n".join(problems))
            return None
        return dataclasses.replace(
            details,
            name=name,
            date=date_str,
            attendees=split_list(attendees_var.get()),
            emails=emails,
            num_speakers=num_speakers,
            context_files=list(context_files),
            notes=notes_text.get("1.0", tk.END).strip(),
            send_transcript=bool(send_var.get()),
            generate_summary=bool(summary_var.get()),
        )

    def on_ok():
        value = collect()
        if value is not None:
            result["value"] = value
            dlg.destroy()

    btn_row = tk.Frame(dlg, bg=bg)
    btn_row.grid(row=row, column=0, columnspan=2, sticky="e", pady=(14, 0))
    tk.Button(
        btn_row, text="Cancel" if final else "Later", font=(FONT_UI, 11),
        command=dlg.destroy, padx=12, pady=5,
    ).pack(side=tk.RIGHT, padx=(8, 0))
    make_filled_button(
        btn_row, text="Process" if final else "Save", command=on_ok,
        bg="#1E8449", active_bg="#145A32",
        font=(FONT_UI, 11, "bold"), padx=16, pady=6,
    ).pack(side=tk.RIGHT)

    dlg.bind("<Escape>", lambda e: dlg.destroy())
    name_entry.focus_set()
    dlg.grab_set()
    parent.wait_window(dlg)
    return result["value"]
