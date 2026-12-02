"""
Drive the real Tk screens with the microphone and model loading stubbed out:
open the one-off screen, fill in the details dialog through its widgets, end the
meeting, and check the job spec that would be queued. Skipped without a display.
"""
import tkinter as tk
from pathlib import Path

import numpy as np
import pytest

from tests.helpers import make_pdf


def _widgets(root, cls):
    out = []
    for w in root.winfo_children():
        if isinstance(w, cls):
            out.append(w)
        out += _widgets(w, cls)
    return out


def _dialog(app):
    tops = _widgets(app, tk.Toplevel)
    return tops[0] if tops else None


def _when_dialog(app, fn):
    """Run fn(dialog) once a Toplevel is on screen, as a person would. Destroying a
    macOS Tk toplevel before it has been mapped can segfault Tk itself."""
    def poll():
        dlg = _dialog(app)
        if dlg is None or not dlg.winfo_viewable():
            app.after(50, poll)
        else:
            app.after(150, lambda: fn(dlg))
    app.after(50, poll)


def _click_label(dlg, text):
    for w in _widgets(dlg, tk.Label):
        if w.cget("text") == text:
            w.invoke()
            return
    raise AssertionError(f"no button {text!r}")


@pytest.fixture
def app(tmp_path, monkeypatch):
    from config import load_config
    from gui import app as app_mod
    from gui.meeting_screen import MeetingScreen
    # No loader thread at all: the test drives the event loop with update(), not
    # mainloop(), and a worker thread's callback has nowhere safe to land.
    monkeypatch.setattr(app_mod.MeetingTrackerApp, "_load_whisper", lambda self: None)
    monkeypatch.setattr(MeetingScreen, "_init_mic_check", lambda self: None)
    cfg = load_config()
    cfg.oneoff_dir = tmp_path / "oneoff"
    try:
        a = app_mod.MeetingTrackerApp(cfg)
    except tk.TclError:
        pytest.skip("no display")
    a.whisper_ready = True
    yield a
    a.destroy()


def test_oneoff_flow(app, tmp_path, monkeypatch):
    from gui.oneoff_meeting_screen import OneOffMeetingScreen
    from processing import meeting_job

    queued = []
    monkeypatch.setattr(meeting_job, "start", lambda registry, spec: queued.append(spec))
    pdf = make_pdf(tmp_path / "aim2.pdf", ["Aim two"])
    monkeypatch.setattr(
        "gui.oneoff_meeting_screen.filedialog.askopenfilenames", lambda **kw: (str(pdf),)
    )

    state = {}

    def fill_initial_dialog(dlg):
        entries = _widgets(dlg, tk.Entry)   # name, date, attendees, emails, speakers
        entries[0].delete(0, tk.END); entries[0].insert(0, "Grant planning")
        entries[2].insert(0, "Nick, Maria, Tom")
        state["auto_speakers"] = entries[4].get()      # auto-filled from attendees
        entries[3].insert(0, "maria@x.org, tom@y.org")
        [b for b in _widgets(dlg, tk.Button) if b.cget("text") == "Add…"][0].invoke()
        _widgets(dlg, tk.Text)[0].insert("1.0", "Aim 2 planning")
        _click_label(dlg, "Save")

    _when_dialog(app, fill_initial_dialog)
    app.show_screen(OneOffMeetingScreen)
    screen = app._current_screen
    deadline = 0
    while screen._details.name != "Grant planning" and deadline < 100:
        app.update(); app.after(50); deadline += 1

    d = screen._details
    assert state["auto_speakers"] == "3"
    assert d.name == "Grant planning" and d.attendees == ["Nick", "Maria", "Tom"]
    assert d.emails == ["maria@x.org", "tom@y.org"] and d.num_speakers == 3
    assert d.context_files == [str(pdf)] and d.notes == "Aim 2 planning" and d.send_transcript
    assert screen._title_label.cget("text") == "One-off: Grant planning"

    # End the meeting: the confirmation dialog appears; press Process.
    screen._full_audio = np.zeros(16000, dtype=np.float32)
    _when_dialog(app, lambda dlg: _click_label(dlg, "Process"))
    screen._finalize()

    (spec,) = queued
    assert spec.trainee.name == "Grant planning"
    assert spec.trainee.folder.parent == tmp_path / "oneoff"
    assert (spec.trainee.folder / "meeting.json").exists()
    assert spec.num_speakers == 3 and spec.keep_transcripts is True
    assert spec.meeting_date_str == d.date and spec.load_diarizer
    assert spec.cleanup_audio_path == spec.save_audio_to
    assert spec.cleanup_audio_path.parent == app.config_.audio_temp_dir


def test_cancel_final_dialog_keeps_recording(app, monkeypatch):
    from gui import oneoff_meeting_screen as mod
    from processing import meeting_job
    queued = []
    monkeypatch.setattr(meeting_job, "start", lambda registry, spec: queued.append(spec))
    monkeypatch.setattr(mod.OneOffMeetingScreen, "_ask_initial_details", lambda self: None)
    monkeypatch.setattr(mod, "ask_oneoff_details", lambda *a, **k: None)
    app.show_screen(mod.OneOffMeetingScreen)
    screen = app._current_screen
    screen._ending = True
    screen._full_audio = np.zeros(10, dtype=np.float32)
    screen._finalize()
    assert not queued and screen._ending is False
    assert "not processed" in screen._status_label.cget("text")


def test_trainee_meeting_screen_still_builds(app, tmp_path):
    """The hook refactor must leave the trainee screen as it was."""
    from gui.meeting_screen import MeetingScreen
    from storage.trainee import create_trainee
    t = create_trainee(tmp_path / "trainees", "Test Person")
    app.show_screen(MeetingScreen, trainee=t)
    screen = app._current_screen
    app.update()
    assert screen._title_label.cget("text").startswith("Meeting with Test Person")
    assert screen._keep_transcripts_var.get() is True
    assert screen._num_speakers_var.get() == "2"
    tabs = [screen._rec_notebook.tab(i, "text").strip() for i in screen._rec_notebook.tabs()]
    assert tabs == ["Action Items", "Last Summary"]


def test_call_soon_from_thread(app):
    import threading
    seen = []
    threading.Thread(target=lambda: app.call_soon(seen.append, threading.current_thread().name)).start()
    for _ in range(40):
        app.update(); app.after(25)
        if seen:
            break
    assert seen and seen[0] != "MainThread"


def test_past_oneoffs_screen(app, tmp_path):
    from datetime import datetime
    from gui.oneoff_list_screen import OneOffListScreen
    from storage.oneoff import OneOffDetails, create_oneoff_meeting
    old = create_oneoff_meeting(app.config_.oneoff_dir, OneOffDetails.new(datetime(2026, 9, 1, 9, 0)))
    d = OneOffDetails.new(datetime(2026, 9, 23, 14, 30)); d.name = "Grant planning"
    new = create_oneoff_meeting(app.config_.oneoff_dir, d)
    new.summary_path(d.date).write_text("# Meeting Summary: Grant planning\n- decided things")
    old.diarized_transcript_path(old.details.date).write_text("[Nick]: only a transcript here")

    app.show_screen(OneOffListScreen)
    s = app._current_screen
    app.update()
    assert s._listbox.size() == 2
    assert "Grant planning" in s._listbox.get(0) and "(unnamed meeting)" in s._listbox.get(1)
    assert "decided things" in s._summary_text.get("1.0", tk.END)
    assert "No transcript saved" in s._transcript_text.get("1.0", tk.END)
    assert s._notebook.index("current") == 0

    s._listbox.selection_clear(0, tk.END); s._listbox.selection_set(1); s._on_select()
    assert "only a transcript here" in s._transcript_text.get("1.0", tk.END)
    assert "No summary yet" in s._summary_text.get("1.0", tk.END)
    assert s._notebook.index("current") == 1          # lands on the tab with content
    assert str(old.folder) in s._details_text.get("1.0", tk.END)


def test_quit_asks_while_recording(app, monkeypatch):
    from gui import app as app_mod
    from gui.meeting_screen import MeetingScreen
    asked = []
    monkeypatch.setattr(app_mod.messagebox, "askyesno", lambda *a, **k: asked.append(a) or False)
    destroyed = []
    monkeypatch.setattr(app, "destroy", lambda: destroyed.append(1))
    app._on_close()                                   # idle: quits without asking
    assert destroyed == [1] and not asked
    app._current_screen = type("S", (), {"_recording": True})()
    app._on_close()                                   # recording: asks, "No" keeps it open
    assert len(asked) == 1 and "RECORDING" in asked[0][1] and destroyed == [1]
    monkeypatch.undo()


def test_past_oneoffs_refreshes_when_job_finishes(app):
    from datetime import datetime
    from gui.oneoff_list_screen import OneOffListScreen
    from storage.oneoff import OneOffDetails, create_oneoff_meeting
    app.show_screen(OneOffListScreen)
    s = app._current_screen
    app.update()
    assert s._listbox.size() == 0
    create_oneoff_meeting(app.config_.oneoff_dir, OneOffDetails.new(datetime(2026, 9, 23, 9, 0)))
    job = app.jobs.create("x")
    app.jobs.report(job, "working")          # progress tick: no rescan
    for _ in range(5):
        app.update(); app.after(40)
    assert s._listbox.size() == 0
    app.jobs.succeed(job, "done")            # finished: rescan picks up the folder
    for _ in range(10):
        app.update(); app.after(40)
    assert s._listbox.size() == 1
