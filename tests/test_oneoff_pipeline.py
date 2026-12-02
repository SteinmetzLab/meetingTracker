"""One-off summary stage, with the Claude call and SMTP stubbed out."""
from datetime import datetime

import pytest

from ai import summarizer
from processing import pipeline
from storage.oneoff import OneOffDetails, create_oneoff_meeting
from tests.helpers import fake_config, make_pdf

CLAUDE_OUTPUT = """<!-- SPEAKER_ASSIGNMENT: Speaker 1=Nick, Speaker 3=Tom -->
# Meeting Summary: Grant planning — 2026-09-23

## A. Overview
- Planned aim 2.

## B. Action Items
### Maria
- [ ] Send power analysis to Tom (by Friday)
### Owner unclear
- [ ] Price an alternative camera

## C. Decisions
- Keep DCZ at 0.1 mg/kg.

## F. Questions Addressed to Claude
- [ ] not an action item
"""


@pytest.fixture
def meeting(tmp_path):
    d = OneOffDetails.new(datetime(2026, 9, 23, 14, 30))
    d.name = "Grant planning"
    d.attendees = ["Nick", "Maria", "Tom"]
    d.emails = ["maria@x.org", "PROF@uw.edu"]
    m = create_oneoff_meeting(tmp_path / "oneoff", d)
    m.diarized_transcript_path(d.date).write_text(
        "[Speaker 1]: hi\n[Speaker 2]: hello\n[Speaker 3]: cameras", encoding="utf-8"
    )
    return m


@pytest.fixture
def sent(monkeypatch):
    calls = []
    monkeypatch.setattr(pipeline, "send_email", lambda **kw: calls.append(kw))
    monkeypatch.setattr(pipeline, "generate_oneoff_summary", lambda **kw: CLAUDE_OUTPUT)
    return calls


def test_oneoff_summary_stage(tmp_path, meeting, sent):
    cfg = fake_config(tmp_path)
    path, problem = pipeline.generate_and_deliver_oneoff_summary(
        cfg, meeting, "[Speaker 1]: hi", meeting.details.date, keep_transcripts=True,
    )
    assert problem is None
    text = path.read_text()
    assert "SPEAKER_ASSIGNMENT" not in text
    assert "- [ ] `2026-09-23.1` Send power analysis" in text
    assert "- [ ] `2026-09-23.2` Price an alternative camera" in text
    assert "- [ ] not an action item" in text          # section F left alone

    diarized = meeting.diarized_transcript_path(meeting.details.date).read_text()
    assert "[Nick]: hi" in diarized and "[Speaker 2]: hello" in diarized and "[Tom]:" in diarized

    (call,) = sent
    # Supervisor already listed (different case), so not added twice.
    assert call["recipients"] == ["maria@x.org", "PROF@uw.edu"]
    assert call["subject"] == "Meeting Summary: Grant planning — 2026-09-23"
    assert [p.name for p in call["attachments"]] == [
        path.name, meeting.diarized_transcript_path(meeting.details.date).name,
    ]
    assert meeting.diarized_transcript_path(meeting.details.date).exists()   # kept


def test_supervisor_added_and_transcripts_dropped(tmp_path, meeting, sent):
    meeting.details.emails = ["maria@x.org"]
    cfg = fake_config(tmp_path)
    path, _ = pipeline.generate_and_deliver_oneoff_summary(
        cfg, meeting, "x", meeting.details.date, keep_transcripts=False,
    )
    assert sent[0]["recipients"] == ["maria@x.org", "prof@uw.edu"]
    assert [p.name for p in sent[0]["attachments"]] == [path.name]
    assert not meeting.diarized_transcript_path(meeting.details.date).exists()


def test_email_problem_reported(tmp_path, meeting, monkeypatch):
    monkeypatch.setattr(pipeline, "generate_oneoff_summary", lambda **kw: CLAUDE_OUTPUT)

    def boom(**kw):
        raise pipeline.EmailError("SMTP send failed: auth")
    monkeypatch.setattr(pipeline, "send_email", boom)
    _, problem = pipeline.generate_and_deliver_oneoff_summary(
        fake_config(tmp_path), meeting, "x", meeting.details.date,
    )
    assert "auth" in problem

    _, problem = pipeline.generate_and_deliver_oneoff_summary(
        fake_config(tmp_path, smtp_host=""), meeting, "x", meeting.details.date,
    )
    assert problem == "smtp_host is not configured"


def test_context_notes_appended_to_summary(tmp_path, meeting, sent):
    meeting.details.context_files = [str(tmp_path / "gone.pdf")]
    path, _ = pipeline.generate_and_deliver_oneoff_summary(
        fake_config(tmp_path), meeting, "x", meeting.details.date,
    )
    assert "*Context documents:* Context file 'gone.pdf' was not used" in path.read_text()


def test_prompt_contents(tmp_path, meeting, monkeypatch):
    captured = {}
    monkeypatch.setattr(summarizer, "_create_summary",
                        lambda config, system, content, **kw: captured.update(system=system, content=content, **kw) or "ok")
    pdf = make_pdf(tmp_path / "aim2.pdf", ["Aim two"])
    (tmp_path / "agenda.txt").write_text("1. cameras {not a format field}")
    meeting.details.context_files = [str(pdf), str(tmp_path / "agenda.txt")]
    meeting.details.notes = "Planning aim 2 of the R01."
    from storage.context_docs import load_context
    summarizer.generate_oneoff_summary(
        fake_config(tmp_path), meeting, "[Speaker 1]: {braces} stay", load_context(meeting.details.context_files),
    )
    content = captured["content"]
    assert content[0]["type"] == "document"              # PDF first
    text = content[-1]["text"]
    assert content[-1]["type"] == "text"
    assert "Nick, Maria, Tom" in text
    assert "Planning aim 2 of the R01." in text
    assert "- aim2.pdf (PDF, 1 pages, attached as a document)" in text
    assert '<context_document name="agenda.txt">' in text and "{not a format field}" in text
    assert "{braces} stay" in text
    assert "# Meeting Summary: Grant planning — 2026-09-23" in text
    assert "one-off meeting" in captured["system"]
    assert captured["thinking"] is True


def test_prompt_without_context_is_plain_string(tmp_path, meeting, monkeypatch):
    captured = {}
    monkeypatch.setattr(summarizer, "_create_summary",
                        lambda config, system, content, **kw: captured.update(content=content) or "ok")
    summarizer.generate_oneoff_summary(fake_config(tmp_path), meeting, "hi", None)
    assert isinstance(captured["content"], str)
    assert "(None attached.)" in captured["content"] and "(None.)" in captured["content"]


class _NoDiarizer:
    is_loaded = False


class _FakeTranscriber:
    is_loaded = True

    def transcribe_long(self, audio, on_progress=None):
        return "plain words"


def test_fallback_transcript_is_saved(tmp_path, meeting):
    import numpy as np
    cfg = fake_config(tmp_path)
    text = pipeline.build_transcript_for_summary(
        cfg, _FakeTranscriber(), _NoDiarizer(), meeting,
        np.zeros(16000, dtype=np.float32), meeting.details.date, num_speakers=None,
    )
    assert text == "plain words"
    saved = meeting.transcript_path(meeting.details.date).read_text()
    assert "no speaker labels" in saved and "plain words" in saved


def test_contradicted_speaker_map_is_not_applied(tmp_path, meeting, monkeypatch):
    # Claude claims Speaker 1 is Nick, but Speaker 1 says "Thanks, Nick".
    monkeypatch.setattr(pipeline, "generate_oneoff_summary", lambda **kw:
                        "<!-- SPEAKER_ASSIGNMENT: Speaker 1=Nick, Speaker 2=Maria -->\n# S\n## A. Overview\n- x\n")
    monkeypatch.setattr(pipeline, "send_email", lambda **kw: None)
    transcript = "[Speaker 2]: hi all\n[Speaker 1]: Thanks, Nick. Here is the draft."
    p = meeting.diarized_transcript_path(meeting.details.date)
    p.write_text(transcript)
    path, _ = pipeline.generate_and_deliver_oneoff_summary(
        fake_config(tmp_path), meeting, transcript, meeting.details.date,
    )
    assert p.read_text() == transcript               # left with generic labels
    assert "SPEAKER_ASSIGNMENT" not in path.read_text()
