"""Regression tests for review findings."""
from types import SimpleNamespace

import pytest

from notifications import emailer
from processing import meeting_job
from processing.jobs import JobRegistry
from storage import context_docs
from storage.context_docs import load_context
from tests.helpers import fake_config, make_pdf


def test_blank_transcript_fails_job_without_summary(tmp_path, monkeypatch):
    called = []
    monkeypatch.setattr(meeting_job.pipeline, "generate_and_deliver_summary",
                        lambda **kw: called.append(kw))
    registry = JobRegistry(marshal=lambda fn: fn())
    job = registry.create("x")
    spec = meeting_job.MeetingJobSpec(
        config=fake_config(tmp_path), transcriber=None, diarizer=None,
        trainee=SimpleNamespace(name="T"), meeting_date_str="2026-09-23",
        save_audio_to=tmp_path / "a.wav",
    )
    spec._state["transcript"] = "   "
    meeting_job._run_summary_stage(registry, job, spec)
    assert not called
    from processing.jobs import FAILED
    assert job.state == FAILED and job.on_retry is None
    assert "No speech was transcribed" in job.error and "a.wav" in job.error


def test_missing_smtp_password_is_an_error(monkeypatch):
    import keyring
    monkeypatch.setattr(keyring, "get_password", lambda *a: None)
    cfg = SimpleNamespace(smtp_host="smtp.example.org", smtp_port=587,
                          smtp_username="me@example.org", smtp_password="")
    with pytest.raises(emailer.EmailError, match="no SMTP password"):
        emailer.send_email(cfg, "s", "b", ["a@b.org"])


def test_pdf_page_limit_is_per_request(tmp_path, monkeypatch):
    monkeypatch.setattr(context_docs, "MAX_NATIVE_PDF_PAGES", 3)
    a = make_pdf(tmp_path / "a.pdf", ["one", "two"])
    b = make_pdf(tmp_path / "b.pdf", ["three", "four"])
    ctx = load_context([a, b])
    assert len(ctx.blocks) == 1                      # a fits, a+b would be 4 pages
    assert ctx.texts[0][0] == "b.pdf"


def test_pdf_sent_natively_without_page_count(tmp_path, monkeypatch):
    monkeypatch.setattr(context_docs, "_pdf_page_count", lambda path: None)
    ctx = load_context([make_pdf(tmp_path / "a.pdf", ["x"])])
    assert len(ctx.blocks) == 1 and "page count unknown" in ctx.manifest[0]


def test_prompt_has_weekday(tmp_path, monkeypatch):
    from datetime import datetime
    from ai import summarizer
    from storage.oneoff import OneOffDetails, create_oneoff_meeting
    captured = {}
    monkeypatch.setattr(summarizer, "_create_summary",
                        lambda c, system, content, **kw: captured.update(c=content, s=system) or "ok")
    m = create_oneoff_meeting(tmp_path, OneOffDetails.new(datetime(2026, 9, 23, 9, 0)))
    summarizer.generate_oneoff_summary(fake_config(tmp_path), m, "hi")
    assert "2026-09-23 (Wednesday)" in captured["c"]
    assert "Keep deadlines as spoken" in captured["s"]


def test_trainee_summary_stage_unchanged(tmp_path, monkeypatch):
    """generate_and_deliver_summary() after the summarizer/pipeline refactor."""
    from processing import pipeline
    from storage.trainee import create_trainee
    t = create_trainee(tmp_path, "Ann Lee")
    (t.profile_path).write_text("# Trainee Profile: Ann Lee\n- **Email**: ann@uw.edu\n")
    t.diarized_transcript_path("2026-09-23").write_text("[Speaker 1]: hi\n[Speaker 2]: yo")
    out = ("<!-- SPEAKER_ASSIGNMENT: Speaker 1=Prof, Speaker 2=Ann Lee -->\n# Meeting Summary\n"
           "## A. Overview\n- x\n## B. Action Items (This Meeting)\n- [ ] Ann: do it\n"
           "## C. Unresolved Action Items (Carried Forward)\n- [ ] `2026-09-01.2` old\n")
    monkeypatch.setattr(pipeline, "generate_summary", lambda **kw: out)
    sent = []
    monkeypatch.setattr(pipeline, "send_summary_email", lambda **kw: sent.append(kw))
    monkeypatch.setattr(pipeline, "_extract_lab_knowledge", lambda *a, **k: None)
    path = pipeline.generate_and_deliver_summary(
        fake_config(tmp_path), t, "[Speaker 1]: hi", "2026-09-23", keep_transcripts=True,
    )
    text = path.read_text()
    assert "- [ ] `2026-09-23.1` Ann: do it" in text and "- [ ] `2026-09-01.2` old" in text
    assert "[Prof]: hi" in t.diarized_transcript_path("2026-09-23").read_text()
    assert sent[0]["trainee_email"] == "ann@uw.edu"
    assert len(sent[0]["attachments"]) == 2


def test_trainee_prompt_has_weekday(tmp_path, monkeypatch):
    from ai import summarizer
    from storage.trainee import create_trainee
    captured = {}
    monkeypatch.setattr(summarizer, "_create_summary",
                        lambda c, system, content, **kw: captured.update(c=content, s=system) or "ok")
    t = create_trainee(tmp_path, "Ann Lee")
    summarizer.generate_summary(fake_config(tmp_path), t, "hi", meeting_date="2026-05-11b")
    assert "Transcript of Today's Meeting (2026-05-11b, Monday)" in captured["c"]
    assert "Keep deadlines as spoken" in captured["s"]
    assert summarizer._weekday("not a date") == "weekday unknown"
