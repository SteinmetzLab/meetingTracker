"""
Context documents for one-off meetings: files the organizer attaches (an agenda, a
paper, a draft aim, slides exported to PDF) that are sent to Claude alongside the
transcript so the summary can get names, terms and numbers right.

Two ways a file reaches the API:

- PDFs are sent natively as `document` content blocks. Claude then sees each page
  as text *and* as an image, so figures, tables and scanned pages survive; text
  extraction would drop all of that.
- Everything else is converted to plain text here (.docx via python-docx, text-like
  formats read directly) and inlined in the prompt.

A PDF that is too large to send natively (page or byte limits below) falls back to
pypdf text extraction, which loses figures and returns nothing for scanned pages;
that is reported in the returned notes rather than hidden.

Failures never raise: an unreadable file is skipped and described in `notes`, so a
broken attachment cannot cost the meeting its summary.
"""
import base64
import logging
from dataclasses import dataclass, field
from pathlib import Path

logger = logging.getLogger(__name__)

# Native-PDF limits, for the whole request (all attached PDFs together). The API
# allows 32 MB per request and 600 pages on 1M-context models (100 on 200k-context
# ones). Stay well inside both: the request also carries the transcript, base64
# inflates bytes by 4/3, and 100 pages holds whichever model config.json names.
MAX_NATIVE_PDF_PAGES = 100
MAX_NATIVE_PDF_BYTES_TOTAL = 18 * 1024 * 1024

# Extracted text is inlined in the prompt. ~400k characters is ~100k tokens, which
# with 100 PDF pages and a long transcript still fits a 200k-context model; past
# that the remainder is cut with a visible marker (and a note), never silently.
MAX_TEXT_CHARS_TOTAL = 400_000

TEXT_SUFFIXES = {".txt", ".md", ".markdown", ".csv", ".tsv", ".json", ".rst", ".tex", ".html", ".htm", ".py", ".m"}
SUPPORTED_SUFFIXES = {".pdf", ".docx"} | TEXT_SUFFIXES

FILETYPES = [
    ("Documents", " ".join(f"*{s}" for s in sorted(SUPPORTED_SUFFIXES))),
    ("All files", "*.*"),
]


@dataclass
class LoadedContext:
    # Anthropic content blocks (native PDFs), placed before the prompt text.
    blocks: list = field(default_factory=list)
    # (file name, extracted text) pairs, inlined in the prompt.
    texts: list = field(default_factory=list)
    # One line per file describing how it was sent, for the prompt's manifest.
    manifest: list = field(default_factory=list)
    # Human-readable problems (unreadable files, truncation, fallbacks).
    notes: list = field(default_factory=list)


def unsupported_reason(path: Path) -> str:
    """Why this file cannot be used as context, or "" if it can. For dialog validation."""
    if not path.exists():
        return "file not found"
    if not path.is_file():
        return "not a file"
    suffix = path.suffix.lower()
    if suffix == ".doc":
        return "old .doc format is not supported; save it as .docx or PDF"
    if suffix in (".ppt", ".pptx", ".key"):
        return "slide decks are not supported directly; export to PDF"
    if suffix not in SUPPORTED_SUFFIXES:
        return f"unsupported file type '{suffix or '(none)'}'"
    return ""


def _pdf_page_count(path: Path):
    try:
        from pypdf import PdfReader
        return len(PdfReader(str(path)).pages)
    except Exception:
        logger.exception("Could not count pages in %s", path.name)
        return None


def extract_pdf_text(path: Path) -> str:
    from pypdf import PdfReader
    reader = PdfReader(str(path))
    parts = []
    for i, page in enumerate(reader.pages, start=1):
        text = (page.extract_text() or "").strip()
        if text:
            parts.append(f"[Page {i}]\n{text}")
    return "\n\n".join(parts)


def extract_docx_text(path: Path) -> str:
    """Paragraphs in order, then tables as tab-separated rows. python-docx does not
    expose body order across paragraphs and tables, so tables come after the text."""
    import docx
    document = docx.Document(str(path))
    parts = [p.text for p in document.paragraphs if p.text.strip()]
    for t_index, table in enumerate(document.tables, start=1):
        rows = ["\t".join(cell.text.strip() for cell in row.cells) for row in table.rows]
        if rows:
            parts.append(f"[Table {t_index}]\n" + "\n".join(rows))
    return "\n".join(parts)


def _read_text_file(path: Path) -> str:
    raw = path.read_bytes()
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError:
        return raw.decode("latin-1")


def load_context(paths) -> LoadedContext:
    """Turn the attached files into content blocks and inline text. Never raises."""
    ctx = LoadedContext()
    native_bytes = 0
    native_pages = 0

    for raw_path in paths or []:
        path = Path(raw_path)
        name = path.name
        reason = unsupported_reason(path)
        if reason:
            ctx.notes.append(f"Context file '{name}' was not used: {reason}.")
            continue

        suffix = path.suffix.lower()
        try:
            if suffix == ".pdf":
                size = path.stat().st_size
                # None when pypdf is missing or cannot parse the file; the API may
                # still read it, so that alone is no reason not to send it.
                pages = _pdf_page_count(path)
                fits = (
                    native_pages + (pages or 0) <= MAX_NATIVE_PDF_PAGES
                    and native_bytes + size <= MAX_NATIVE_PDF_BYTES_TOTAL
                )
                if fits:
                    data = base64.standard_b64encode(path.read_bytes()).decode("ascii")
                    ctx.blocks.append({
                        "type": "document",
                        "source": {"type": "base64", "media_type": "application/pdf", "data": data},
                        "title": name,
                    })
                    native_bytes += size
                    native_pages += pages or 0
                    counted = f"{pages} pages" if pages is not None else "page count unknown"
                    ctx.manifest.append(f"{name} (PDF, {counted}, attached as a document)")
                    continue
                # Too big to send natively: extract the text layer instead.
                text = extract_pdf_text(path)
                why = "over the attachment page/size limit"
                ctx.notes.append(
                    f"Context file '{name}' ({why}) was sent as extracted text only; "
                    "figures and any scanned pages were not seen."
                )
                if not text.strip():
                    ctx.notes.append(f"Context file '{name}' has no extractable text (scanned?).")
                    continue
                ctx.texts.append((name, text))
                ctx.manifest.append(f"{name} (PDF, text extracted, included below)")
            elif suffix == ".docx":
                text = extract_docx_text(path)
                if not text.strip():
                    ctx.notes.append(f"Context file '{name}' contained no text.")
                    continue
                ctx.texts.append((name, text))
                ctx.manifest.append(f"{name} (Word document, text extracted, included below)")
            else:
                text = _read_text_file(path)
                if not text.strip():
                    ctx.notes.append(f"Context file '{name}' is empty.")
                    continue
                ctx.texts.append((name, text))
                ctx.manifest.append(f"{name} (text file, included below)")
        except Exception as e:
            logger.exception("Could not read context file %s", path)
            ctx.notes.append(f"Context file '{name}' could not be read: {e}")

    _cap_text(ctx)
    for note in ctx.notes:
        logger.warning(note)
    return ctx


def _cap_text(ctx: LoadedContext) -> None:
    total = sum(len(t) for _, t in ctx.texts)
    if total <= MAX_TEXT_CHARS_TOTAL:
        return
    budget = MAX_TEXT_CHARS_TOTAL
    capped = []
    for name, text in ctx.texts:
        if budget <= 0:
            capped.append((name, f"[Omitted: context text limit reached; {len(text):,} characters not sent.]"))
            ctx.notes.append(f"Context file '{name}' was omitted: combined context text exceeded the limit.")
            continue
        if len(text) > budget:
            omitted = len(text) - budget
            text = text[:budget] + f"\n\n[Truncated: {omitted:,} further characters not sent.]"
            ctx.notes.append(f"Context file '{name}' was truncated ({omitted:,} characters not sent).")
        budget -= len(text)
        capped.append((name, text))
    ctx.texts = capped


def render_inline_text(ctx: LoadedContext) -> str:
    """The extracted-text documents, tagged so the model can tell them apart."""
    return "\n\n".join(
        f'<context_document name="{name}">\n{text.strip()}\n</context_document>'
        for name, text in ctx.texts
    )
