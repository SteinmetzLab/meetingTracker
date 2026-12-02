import json
from datetime import datetime

from storage.oneoff import (
    OneOffDetails, create_oneoff_meeting, parse_emails, split_list,
)


def test_split_list():
    assert split_list(" Nick, Maria ;Tom\n\n, ") == ["Nick", "Maria", "Tom"]
    assert split_list("") == []


def test_parse_emails():
    valid, invalid = parse_emails("a@uw.edu, Maria <m@x.org>; bad-address, A@UW.EDU,  ")
    assert valid == ["a@uw.edu", "m@x.org"]          # de-duplicated case-insensitively
    assert invalid == ["bad-address"]
    assert parse_emails("") == ([], [])
    assert parse_emails("no at sign")[1] == ["no at sign"]


def test_folder_and_paths_default_name(tmp_path):
    d = OneOffDetails.new(datetime(2026, 9, 23, 14, 30))
    assert d.name == "Meeting 2026-09-23 14:30" and d.date == "2026-09-23"
    m = create_oneoff_meeting(tmp_path, d)
    assert m.folder.name == "2026-09-23_1430_Meeting"
    assert m.summary_path("2026-09-23").name == "2026-09-23_Meeting_Summary.md"
    assert m.diarized_transcript_path("2026-09-23").parent == m.folder
    assert json.loads(m.metadata_path.read_text())["name"] == d.name


def test_folder_named_and_deduplicated(tmp_path):
    d = OneOffDetails.new(datetime(2026, 9, 23, 14, 30))
    d.name = "Grant planning w/ Smith lab!"
    a = create_oneoff_meeting(tmp_path, d)
    b = create_oneoff_meeting(tmp_path, d)
    assert a.folder.name == "2026-09-23_1430_Grant_planning_w_Smith_lab"
    assert b.folder.name == "2026-09-23_1430_Grant_planning_w_Smith_lab_b"
    assert a.summary_path("2026-09-23").name == "2026-09-23_Grant_planning_w_Smith_lab_Summary.md"


def test_list_and_find_files(tmp_path):
    from storage.oneoff import find_summary, find_transcript, list_oneoff_meetings
    a = create_oneoff_meeting(tmp_path, OneOffDetails.new(datetime(2026, 9, 1, 9, 0)))
    d = OneOffDetails.new(datetime(2026, 9, 23, 14, 30)); d.name = "Grant planning"
    b = create_oneoff_meeting(tmp_path, d)
    (tmp_path / "2026-09-10_1100_Broken").mkdir()
    (tmp_path / "2026-09-10_1100_Broken" / "meeting.json").write_text("{not json")
    b.summary_path("2026-09-23").write_text("# S")
    b.transcript_path("2026-09-23").write_text("plain")
    b.diarized_transcript_path("2026-09-23").write_text("diarized")

    ms = list_oneoff_meetings(tmp_path)
    assert [m.folder.name for m in ms] == [b.folder.name, "2026-09-10_1100_Broken", a.folder.name]
    assert ms[0].name == "Grant planning" and ms[0].details.attendees == []
    assert ms[1].name == "Broken" and ms[1].details.date == "2026-09-10"
    assert ms[1].details.started_at == "2026-09-10T11:00:00"
    assert find_summary(ms[0]).name.endswith("_Summary.md")
    assert find_transcript(ms[0]).read_text() == "diarized"     # diarized preferred
    assert find_summary(ms[2]) is None and find_transcript(ms[2]) is None
    assert list_oneoff_meetings(tmp_path / "nope") == []
