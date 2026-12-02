"""
Past one-off meetings: a list of every folder under `config.oneoff_dir`, newest
first, with the selected meeting's summary, transcript and details in tabs.

Read-only. The list refreshes when a background job finishes, so a meeting that
was still processing when the screen opened appears with its summary once done.
"""
import logging
import tkinter as tk
from datetime import datetime
from tkinter import font as tkfont
from tkinter import ttk

from gui.oneoff_meeting_screen import details_markdown
from gui.widgets import FONT_UI, make_scrolled_text, make_status_bar, open_path, render_markdown, make_link_button
from processing.jobs import DONE
from storage.file_io import read_text
from storage.oneoff import OneOffMeeting, find_summary, find_transcript, list_oneoff_meetings

logger = logging.getLogger(__name__)


def list_label(meeting: OneOffMeeting) -> str:
    d = meeting.details
    try:
        when = datetime.fromisoformat(d.started_at).strftime("%Y-%m-%d %H:%M")
    except ValueError:
        when = d.date
    name = d.name
    if name == d.default_name:
        name = "(unnamed meeting)"
    return f"  {when}   {name}"


class OneOffListScreen(tk.Frame):

    def __init__(self, parent):
        super().__init__(parent, bg="#F7F8FA")
        self._app = parent
        self._meetings: list[OneOffMeeting] = []
        self._selected_folder = None
        self._seen_done: set[int] = set()
        self._build_ui()
        self._refresh_list()
        self._app.jobs.subscribe(self._on_jobs_changed)

    def destroy(self):
        self._app.jobs.unsubscribe(self._on_jobs_changed)
        super().destroy()

    def _build_ui(self) -> None:
        header = tk.Frame(self, bg="#2C3E50", pady=14)
        header.pack(fill=tk.X)
        make_link_button(
            header, text="← Back", command=self._go_back,
            bg="#2C3E50", fg="#A9CCE3", active_bg="#1A252F", font=(FONT_UI, 11),
        ).pack(side=tk.LEFT, padx=14)
        tk.Label(
            header, text="Past One-off Meetings",
            font=tkfont.Font(family=FONT_UI, size=16, weight="bold"),
            bg="#2C3E50", fg="#FFFFFF",
        ).pack(side=tk.LEFT, padx=4)

        body = ttk.PanedWindow(self, orient=tk.HORIZONTAL)
        body.pack(fill=tk.BOTH, expand=True, padx=16, pady=10)

        left = tk.Frame(body, bg="#F7F8FA")
        scrollbar = tk.Scrollbar(left)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        self._listbox = tk.Listbox(
            left, font=(FONT_UI, 12), selectmode=tk.SINGLE, width=38,
            yscrollcommand=scrollbar.set, activestyle="none", exportselection=False,
            relief=tk.FLAT, borderwidth=0, highlightthickness=1,
            highlightcolor="#A9CCE3", highlightbackground="#D5D8DC",
            bg="#FFFFFF", fg="#1C2833",
            selectbackground="#7D3C98", selectforeground="#FFFFFF",
        )
        self._listbox.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        scrollbar.config(command=self._listbox.yview)
        self._listbox.bind("<<ListboxSelect>>", self._on_select)
        body.add(left, weight=1)

        right = tk.Frame(body, bg="#F7F8FA")
        self._notebook = ttk.Notebook(right)
        self._notebook.pack(fill=tk.BOTH, expand=True)
        self._summary_text = self._add_tab("Summary")
        self._transcript_text = self._add_tab("Transcript")
        self._details_text = self._add_tab("Details")
        body.add(right, weight=3)

        bar = tk.Frame(self, bg="#F7F8FA")
        bar.pack(fill=tk.X, padx=16, pady=(0, 12))
        for text, command in (
            ("Open Folder", self._open_folder),
            ("Open Transcript File", lambda: self._open_file(find_transcript)),
            ("Open Summary File", lambda: self._open_file(find_summary)),
        ):
            tk.Button(
                bar, text=text, font=(FONT_UI, 11), command=command,
                padx=14, pady=6, bg="#FFFFFF", fg="#2E86C1", relief=tk.FLAT,
                highlightthickness=1, highlightbackground="#2E86C1", cursor="hand2",
            ).pack(side=tk.RIGHT, padx=(8, 0))

        self._status_bar = make_status_bar(self)
        self._status_bar.pack(fill=tk.X, side=tk.BOTTOM)

    def _add_tab(self, title: str):
        frame = tk.Frame(self._notebook, bg="white")
        self._notebook.add(frame, text=f"  {title}  ")
        text = make_scrolled_text(frame, bg="white", fg="#1C2833", font=(FONT_UI, 11))
        text.pack(fill=tk.BOTH, expand=True, padx=8, pady=8)
        return text

    # ------------------------------------------------------------------

    def _refresh_list(self) -> None:
        self._meetings = list_oneoff_meetings(self._app.config_.oneoff_dir)
        self._listbox.delete(0, tk.END)
        for m in self._meetings:
            self._listbox.insert(tk.END, list_label(m))
        self._status(
            f"{len(self._meetings)} one-off meeting(s) in {self._app.config_.oneoff_dir}"
            if self._meetings else
            f"No one-off meetings yet. They are saved to {self._app.config_.oneoff_dir}"
        )

        # Keep the selection across a refresh; otherwise show the newest.
        index = next(
            (i for i, m in enumerate(self._meetings) if m.folder == self._selected_folder), 0
        )
        if self._meetings:
            self._listbox.selection_clear(0, tk.END)
            self._listbox.selection_set(index)
            self._listbox.see(index)
            self._show(self._meetings[index])
        else:
            for w in (self._summary_text, self._transcript_text, self._details_text):
                render_markdown(w, "(No one-off meetings yet.)", font=(FONT_UI, 11))

    def _on_jobs_changed(self) -> None:
        # Fires on every progress tick; only a newly finished job can add files.
        done = {j.id for j in self._app.jobs.jobs() if j.state == DONE}
        if done - self._seen_done:
            self._seen_done = done
            self._refresh_list()

    def _on_select(self, event=None) -> None:
        sel = self._listbox.curselection()
        if sel:
            self._show(self._meetings[sel[0]])

    def _show(self, meeting: OneOffMeeting) -> None:
        self._selected_folder = meeting.folder
        summary = find_summary(meeting)
        transcript = find_transcript(meeting)
        render_markdown(
            self._summary_text,
            read_text(summary) if summary else
            "(No summary yet: the meeting may still be processing, or its job "
            "failed. Check the PROCESSING panel below.)",
            font=(FONT_UI, 11),
        )
        render_markdown(
            self._transcript_text,
            read_text(transcript) if transcript else
            "(No transcript saved. \"Send transcript\" was off for this meeting, or "
            "it has not finished processing.)",
            font=(FONT_UI, 11),
        )
        render_markdown(
            self._details_text,
            details_markdown(meeting.details) + f"\n**Folder:** {meeting.folder}\n",
            font=(FONT_UI, 11),
        )
        # Land on whatever exists, so a click shows content rather than a placeholder.
        self._notebook.select(0 if summary or not transcript else 1)

    def _current(self):
        sel = self._listbox.curselection()
        return self._meetings[sel[0]] if sel else None

    def _open_folder(self) -> None:
        m = self._current()
        if m:
            open_path(m.folder)

    def _open_file(self, finder) -> None:
        m = self._current()
        path = finder(m) if m else None
        if path:
            open_path(path)
        else:
            self._status("That file doesn't exist for this meeting.")

    def _status(self, message: str) -> None:
        try:
            self._status_bar.config(text=f"  {message}")
        except tk.TclError:
            pass

    def _go_back(self) -> None:
        from gui.trainee_list_screen import TraineeListScreen
        self._app.show_screen(TraineeListScreen)
