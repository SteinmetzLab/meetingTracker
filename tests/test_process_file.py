"""
"Process Audio File…": a recording from disk run as a one-off, with the Claude
summary optional. Covers the transcript-only job stage (no API call, transcript
copied beside the source audio), decoding .m4a (which libsndfile cannot open),
and the dialog checkbox reaching the job spec.
"""
import tkinter as tk
from datetime import datetime

import numpy as np
import pytest

from tests.test_gui_smoke import _click_label, _when_dialog, _widgets, app  # noqa: F401


def _registry():
    from processing.jobs import JobRegistry
    return JobRegistry(marshal=lambda fn: fn())


def _meeting(tmp_path, generate_summary):
    from storage.oneoff import OneOffDetails, create_oneoff_meeting
    d = OneOffDetails.new(datetime(2026, 10, 1, 14, 11))
    d.name = "Lab sync"
    d.generate_summary = generate_summary
    return create_oneoff_meeting(tmp_path / "oneoff", d)


def test_transcript_only_stage_skips_claude(tmp_path, monkeypatch):
    from processing import meeting_job, pipeline
    calls = []
    monkeypatch.setattr(pipeline, "generate_and_deliver_oneoff_summary",
                        lambda *a, **k: calls.append(1))
    meeting = _meeting(tmp_path, generate_summary=False)
    tpath = meeting.diarized_transcript_path(meeting.details.date)
    tpath.write_text("[Speaker 1]: hello\n", encoding="utf-8")
    src_dir = tmp_path / "zoom"; src_dir.mkdir()
    src = src_dir / "audio123.m4a"; src.write_bytes(b"x")

    reg = _registry()
    job = reg.create("x")
    spec = meeting_job.MeetingJobSpec(
        config=None, transcriber=None, diarizer=None, trainee=meeting,
        meeting_date_str=meeting.details.date, audio_source_path=src,
        keep_transcripts=True,
    )
    spec._state["transcript"] = "[Speaker 1]: hello"
    meeting_job._run_summary_stage(reg, job, spec)

    assert not calls
    assert job.state != "failed" and job.result_path == tpath
    assert tpath.exists()                                   # kept in the meeting folder
    assert (src_dir / tpath.name).read_text(encoding="utf-8") == "[Speaker 1]: hello\n"
    assert src.read_bytes() == b"x"                         # source untouched

    # A second run never overwrites the copy that is already there.
    (src_dir / tpath.name).write_text("edited", encoding="utf-8")
    job2 = reg.create("y")
    meeting_job._run_summary_stage(reg, job2, spec)
    assert (src_dir / tpath.name).read_text(encoding="utf-8") == "edited"
    assert "already exists" in job2.status


def test_summary_stage_still_runs_when_enabled(tmp_path, monkeypatch):
    from processing import meeting_job, pipeline
    calls = []
    monkeypatch.setattr(pipeline, "generate_and_deliver_oneoff_summary",
                        lambda **k: calls.append(1) or (tmp_path / "s.md", None))
    meeting = _meeting(tmp_path, generate_summary=True)
    reg = _registry()
    job = reg.create("x")
    spec = meeting_job.MeetingJobSpec(
        config=None, transcriber=None, diarizer=None, trainee=meeting,
        meeting_date_str=meeting.details.date,
    )
    spec._state["transcript"] = "[Speaker 1]: hello"
    meeting_job._run_summary_stage(reg, job, spec)
    assert calls == [1]


def test_old_meeting_json_defaults_to_summary(tmp_path):
    import json
    from storage.oneoff import load_oneoff_meeting
    m = _meeting(tmp_path, generate_summary=False)
    data = json.loads(m.metadata_path.read_text())
    del data["generate_summary"]
    m.metadata_path.write_text(json.dumps(data))
    assert load_oneoff_meeting(m.folder).details.generate_summary is True


def test_load_wav_decodes_m4a(tmp_path):
    av = pytest.importorskip("av")
    from storage.file_io import load_wav
    path = tmp_path / "tone.m4a"
    sr = 44100
    t = np.arange(sr * 2) / sr
    tone = (0.3 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)
    with av.open(str(path), "w") as out:
        stream = out.add_stream("aac", rate=sr)
        stream.layout = "mono"
        for i in range(0, len(tone), 1024):
            frame = av.AudioFrame.from_ndarray(tone[None, i:i + 1024], format="flt", layout="mono")
            frame.sample_rate = sr
            for pkt in stream.encode(frame):
                out.mux(pkt)
        for pkt in stream.encode(None):
            out.mux(pkt)
    audio = load_wav(path, 16000)
    assert audio.dtype == np.float32
    assert abs(len(audio) / 16000 - 2.0) < 0.1
    assert 0.15 < np.abs(audio).max() < 0.5


def test_process_audio_file_transcript_only(app, tmp_path, monkeypatch):  # noqa: F811
    from gui import oneoff_meeting_screen as mod
    from processing import meeting_job
    queued = []
    monkeypatch.setattr(meeting_job, "start", lambda registry, spec: queued.append(spec))
    src = tmp_path / "audio1782054554.m4a"; src.write_bytes(b"x")
    monkeypatch.setattr(mod.filedialog, "askopenfilename", lambda **kw: str(src))

    def fill(dlg):
        entries = _widgets(dlg, tk.Entry)
        entries[2].insert(0, "Ana, Ben, Cam, Dee, Eli")
        summary_box = [c for c in _widgets(dlg, tk.Checkbutton)
                       if "Generate a summary" in c.cget("text")][0]
        summary_box.invoke()                        # untick: transcript only
        send_box = [c for c in _widgets(dlg, tk.Checkbutton)
                    if "Send transcript" in c.cget("text")][0]
        assert str(send_box.cget("state")) == "disabled"
        _click_label(dlg, "Process")

    _when_dialog(app, fill)
    details = mod.process_audio_file(app, app)
    assert details is not None and details.generate_summary is False
    (spec,) = queued
    assert spec.audio_source_path == src and spec.audio is None
    assert spec.num_speakers == 5                   # auto-filled from the attendees
    assert spec.keep_transcripts is True
    assert spec.cleanup_audio_path is None          # the user's file is never deleted


def test_trainee_list_has_button(app):  # noqa: F811
    from gui.trainee_list_screen import TraineeListScreen
    app.show_screen(TraineeListScreen)
    app.update()
    texts = [w.cget("text") for w in _widgets(app, tk.Button)]
    assert "Process Audio File…" in texts
