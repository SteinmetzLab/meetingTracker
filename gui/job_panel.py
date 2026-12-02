"""
The "Processing" strip at the bottom of the window: one row per background
meeting job, with live status and a progress bar.

Lives on the root window rather than on a screen, so it stays visible while the
professor navigates to the trainee list and starts the next meeting. Rows are
updated in place (not rebuilt) whenever a job's status changes — rebuilding would
restart the indeterminate progress-bar animation on every progress report.
"""
import logging
import tkinter as tk
from tkinter import ttk

from gui.widgets import FONT_UI, open_path
from processing.jobs import DONE, FAILED, JobRegistry

logger = logging.getLogger(__name__)

_BG = "#22303F"
_FG = "#D6DBDF"
_DIM = "#8FA3B5"
_OK = "#58D68D"
_ERR = "#EC7063"

# How long a finished job stays visible before it clears itself.
_AUTO_DISMISS_MS = 25_000

# Rows are capped because the strip shares the root window with the screens:
# unbounded rows push the window past its 960x680 geometry and shove the trainee
# list off-screen. Active jobs sort first, so the overflow is always finished or
# failed work that is about to auto-dismiss anyway.
_MAX_ROWS = 3


class JobPanel(tk.Frame):
    """Subscribes to a JobRegistry and renders its jobs."""

    def __init__(self, parent, registry: JobRegistry):
        super().__init__(parent, bg=_BG)
        self._registry = registry
        self._rows: dict[int, "_JobRow"] = {}

        self._header = tk.Label(
            self, text="", anchor="w", bg=_BG, fg=_DIM,
            font=(FONT_UI, 9, "bold"), padx=12, pady=(4),
        )
        self._body = tk.Frame(self, bg=_BG)
        self._body.pack(fill=tk.X, padx=8, pady=(0, 6))
        self._overflow = tk.Label(
            self, text="", anchor="w", bg=_BG, fg=_DIM,
            font=(FONT_UI, 9), padx=12,
        )
        self._order: list[int] = []
        self._dismiss_scheduled: set[int] = set()

        registry.subscribe(self.refresh)
        self.refresh()

    def refresh(self) -> None:
        """Reconcile rows against the registry. Main thread only."""
        jobs = self._registry.jobs()
        # Active first, then by creation order, so a long-running meeting is never
        # pushed out of view by finished ones.
        jobs.sort(key=lambda j: (not j.is_active, j.id))
        visible = jobs[:_MAX_ROWS]
        visible_ids = {j.id for j in visible}

        for job_id in list(self._rows):
            if job_id not in visible_ids:
                self._rows.pop(job_id).destroy()

        for job in visible:
            row = self._rows.get(job.id)
            if row is None:
                row = _JobRow(self._body, job, self._registry, self._schedule_dismiss)
                self._rows[job.id] = row
            row.update_from_job()

        # Repack only when the order actually changes — repacking on every
        # progress report would flicker.
        order = [j.id for j in visible]
        if order != self._order:
            for job_id in order:
                self._rows[job_id].pack_forget()
                self._rows[job_id].pack(fill=tk.X, pady=1)
            self._order = order

        hidden = len(jobs) - len(visible)
        if hidden > 0:
            self._overflow.config(text=f"+{hidden} more finished")
            if not self._overflow.winfo_ismapped():
                self._overflow.pack(fill=tk.X, pady=(0, 4))
        else:
            self._overflow.pack_forget()

        # The panel owns auto-dismissal (not the row) so an overflowed job with no
        # row of its own still clears itself. Retrying makes a job active again,
        # which re-arms its countdown for a later failure.
        for job in jobs:
            if job.is_active:
                self._dismiss_scheduled.discard(job.id)
            else:
                self._schedule_dismiss(job)

        if jobs:
            active = self._registry.active_count()
            self._header.config(
                text=f"PROCESSING — {active} running" if active
                else "PROCESSING — finished"
            )
            if not self._header.winfo_ismapped():
                self._header.pack(fill=tk.X, before=self._body)
        else:
            self._header.pack_forget()

    def _schedule_dismiss(self, job) -> None:
        """Clear a finished job after a while so the strip empties itself. Armed
        once per job; refresh() re-arms it if the job goes active again."""
        if job.id in self._dismiss_scheduled:
            return
        self._dismiss_scheduled.add(job.id)
        self.after(_AUTO_DISMISS_MS, lambda: self._registry.dismiss(job))


class _JobRow(tk.Frame):
    """One job: label, status line, progress bar, and any action buttons."""

    def __init__(self, parent, job, registry: JobRegistry, schedule_dismiss):
        super().__init__(parent, bg=_BG)
        self._job = job
        self._registry = registry
        self._bar_mode: str | None = None

        left = tk.Frame(self, bg=_BG)
        left.pack(side=tk.LEFT, fill=tk.X, expand=True)

        # Label and status share one line to keep the strip short — it competes
        # with the screen above it for vertical space.
        line = tk.Frame(left, bg=_BG)
        line.pack(side=tk.TOP, fill=tk.X)

        self._label = tk.Label(
            line, text=job.label, anchor="w", bg=_BG, fg=_FG,
            font=(FONT_UI, 10, "bold"),
        )
        self._label.pack(side=tk.LEFT)

        self._status = tk.Label(
            line, text=job.status, anchor="w", bg=_BG, fg=_DIM,
            font=(FONT_UI, 9), justify=tk.LEFT,
        )
        self._status.pack(side=tk.LEFT, padx=(8, 0))

        self._bar = ttk.Progressbar(left, mode="indeterminate")

        self._actions = tk.Frame(self, bg=_BG)
        self._actions.pack(side=tk.RIGHT, padx=(8, 4))

    # -- rendering ---------------------------------------------------------

    def update_from_job(self) -> None:
        job = self._job
        self._status.config(text=job.error or job.status)

        if job.state == DONE:
            self._label.config(fg=_OK)
            self._status.config(fg=_DIM)
            self._hide_bar()
            self._render_actions(done=True)
            return

        if job.state == FAILED:
            self._label.config(fg=_ERR)
            self._status.config(fg=_ERR)
            self._hide_bar()
            self._render_actions(failed=True)
            return

        self._label.config(fg=_FG)
        self._status.config(fg=_DIM)
        self._render_actions()
        self._show_bar(job.fraction)

    def _show_bar(self, fraction) -> None:
        """Determinate while the per-segment loop reports counts; indeterminate
        for diarization and the Claude call, which give no progress signal."""
        want = "determinate" if fraction is not None else "indeterminate"
        if self._bar_mode != want:
            if self._bar_mode == "indeterminate":
                self._bar.stop()
            self._bar.config(mode=want)
            self._bar_mode = want
            if want == "indeterminate":
                self._bar.start(60)
        if want == "determinate":
            self._bar["value"] = (fraction or 0.0) * 100
        if not self._bar.winfo_ismapped():
            self._bar.pack(side=tk.TOP, fill=tk.X, pady=(2, 1))

    def _hide_bar(self) -> None:
        if self._bar_mode == "indeterminate":
            self._bar.stop()
        self._bar_mode = None
        self._bar.pack_forget()

    def _render_actions(self, done: bool = False, failed: bool = False) -> None:
        for child in self._actions.winfo_children():
            child.destroy()
        if failed and self._job.on_retry is not None:
            self._mini("Retry", self._on_retry, "#2E86C1")
        if done and self._job.result_path is not None:
            self._mini("Open", lambda: open_path(self._job.result_path), "#5D6D7E")
        if done or failed:
            self._mini("Dismiss", lambda: self._registry.dismiss(self._job), "#5D6D7E")

    def _mini(self, text, command, bg) -> None:
        btn = tk.Label(
            self._actions, text=text, bg=bg, fg="#FFFFFF",
            font=(FONT_UI, 9), padx=9, pady=3, cursor="hand2",
        )
        btn.pack(side=tk.LEFT, padx=3)
        btn.bind("<Button-1>", lambda e: command())

    def _on_retry(self) -> None:
        retry = self._job.on_retry
        self._dismiss_scheduled = False
        if retry is not None:
            retry()

    def destroy(self) -> None:
        if self._bar_mode == "indeterminate":
            try:
                self._bar.stop()
            except tk.TclError:
                pass
        super().destroy()
