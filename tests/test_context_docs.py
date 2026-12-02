import base64

import docx

from storage import context_docs
from storage.context_docs import load_context, render_inline_text, unsupported_reason
from tests.helpers import make_pdf


def test_pdf_sent_natively(tmp_path):
    pdf = make_pdf(tmp_path / "aim2.pdf", ["Aim two widefield imaging", "Power analysis"])
    ctx = load_context([pdf])
    assert len(ctx.blocks) == 1 and not ctx.texts and not ctx.notes
    block = ctx.blocks[0]
    assert block["type"] == "document"
    assert block["source"]["media_type"] == "application/pdf"
    assert base64.standard_b64decode(block["source"]["data"]) == pdf.read_bytes()
    assert "2 pages" in ctx.manifest[0]


def test_pdf_over_page_limit_falls_back_to_text(tmp_path, monkeypatch):
    monkeypatch.setattr(context_docs, "MAX_NATIVE_PDF_PAGES", 1)
    pdf = make_pdf(tmp_path / "big.pdf", ["Alpha page", "Beta page"])
    ctx = load_context([pdf])
    assert not ctx.blocks
    name, text = ctx.texts[0]
    assert "Alpha page" in text and "[Page 2]" in text and "Beta page" in text
    assert any("extracted text only" in n for n in ctx.notes)


def test_docx_and_text(tmp_path):
    d = docx.Document()
    d.add_paragraph("Agenda: camera selection")
    t = d.add_table(rows=1, cols=2)
    t.cell(0, 0).text, t.cell(0, 1).text = "PCO Edge", "back ordered"
    d.save(tmp_path / "agenda.docx")
    (tmp_path / "notes.md").write_text("# Notes\nDCZ 0.1 mg/kg")
    ctx = load_context([tmp_path / "agenda.docx", tmp_path / "notes.md"])
    inline = render_inline_text(ctx)
    assert "camera selection" in inline and "PCO Edge\tback ordered" in inline
    assert "DCZ 0.1 mg/kg" in inline
    assert '<context_document name="agenda.docx">' in inline
    assert not ctx.notes


def test_bad_files_are_noted_not_raised(tmp_path):
    (tmp_path / "old.doc").write_bytes(b"\xd0\xcf\x11\xe0")
    (tmp_path / "broken.docx").write_bytes(b"not a zip")
    (tmp_path / "empty.txt").write_text("   ")
    ctx = load_context([tmp_path / "old.doc", tmp_path / "missing.pdf",
                        tmp_path / "broken.docx", tmp_path / "empty.txt"])
    assert not ctx.blocks and not ctx.texts
    assert len(ctx.notes) == 4
    assert unsupported_reason(tmp_path / "old.doc").startswith("old .doc")
    (tmp_path / "x.pptx").write_bytes(b"PK")
    assert unsupported_reason(tmp_path / "x.pptx").startswith("slide decks")
    assert unsupported_reason(tmp_path / "nope.pdf") == "file not found"


def test_text_cap_is_visible(tmp_path, monkeypatch):
    monkeypatch.setattr(context_docs, "MAX_TEXT_CHARS_TOTAL", 50)
    (tmp_path / "a.txt").write_text("a" * 40)
    (tmp_path / "b.txt").write_text("b" * 40)
    (tmp_path / "c.txt").write_text("c" * 40)
    ctx = load_context([tmp_path / "a.txt", tmp_path / "b.txt", tmp_path / "c.txt"])
    texts = dict(ctx.texts)
    assert texts["a.txt"] == "a" * 40
    assert texts["b.txt"].startswith("b" * 10) and "[Truncated: 30" in texts["b.txt"]
    assert texts["c.txt"].startswith("[Omitted")
    assert len(ctx.notes) == 2
