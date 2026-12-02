"""
The forgotten-recording guard on MeetingScreen: after AUTO_STOP_AFTER_S it warns
(red banner + countdown), "Keep going" restarts the interval, and letting the
countdown run out stops the recording and opens End & Trim. Intervals are
shortened to fractions of a second and the recorder is stubbed.
"""
import time

import numpy as np
import pytest

from tests.test_gui_smoke import app  # noqa: F401  (fixture)


@pytest.fixture
def screen(app, tmp_path, monkeypatch):  # noqa: F811
    from gui import meeting_screen as ms
    from storage.trainee import create_trainee
    monkeypatch.setattr(ms.MeetingScreen, "AUTO_STOP_AFTER_S", 0.3)
    monkeypatch.setattr(ms.MeetingScreen, "AUTO_STOP_GRACE_S", 0.6)
    monkeypatch.setattr(ms.MeetingScreen, "_beep", lambda self: None)
    monkeypatch.setattr(ms.MeetingScreen, "_bring_to_front", lambda self: None)
    app.start_loading_diarizer = lambda: None
    t = create_trainee(tmp_path / "trainees", "Test Person")
    app.show_screen(ms.MeetingScreen, trainee=t)
    s = app._current_screen
    s._recorder.start = lambda device=None: None
    s._recorder.stop = lambda: np.zeros(16000, dtype=np.float32)
    trims = []
    s._on_end_and_trim = lambda: trims.append(s._stop_recording())
    s._trims = trims
    s._on_begin_recording()
    return s


def _run(app, seconds):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        app.update()
        time.sleep(0.02)


def test_warns_then_auto_stops(app, screen):  # noqa: F811
    _run(app, 0.1)
    assert not screen._autostop_banner.winfo_ismapped()
    _run(app, 1.2)                              # the tick runs once a second
    assert screen._autostop_deadline is not None or screen._trims
    assert "Auto-stopping in" in screen._autostop_label.cget("text")
    _run(app, 1.5)
    assert screen._trims == [True]              # End & Trim opened, recorder stopped
    assert screen._recording is False
    assert not screen._autostop_banner.winfo_ismapped()


def test_keep_going_resets_timer(app, screen):  # noqa: F811
    _run(app, 1.2)
    assert screen._autostop_deadline is not None
    before = screen._autostop_warn_at
    screen._autostop_keep_btn.invoke()
    assert screen._autostop_deadline is None
    assert screen._autostop_warn_at > before
    assert screen._recording and not screen._trims
    assert not screen._autostop_banner.winfo_ismapped()


def test_manual_end_cancels(app, screen):  # noqa: F811
    screen._stop_recording()
    assert screen._autostop_after_id is None and screen._autostop_warn_at is None
    _run(app, 2.5)
    assert not screen._trims
