"""Small fixtures shared by the tests."""
from pathlib import Path
from types import SimpleNamespace


def make_pdf(path: Path, pages: list[str]) -> Path:
    """Write a minimal but valid PDF with one line of Helvetica text per page."""
    objs = []
    n = len(pages)
    # 1: catalog, 2: pages, 3: font, then (page, content) pairs
    kids = " ".join(f"{4 + 2 * i} 0 R" for i in range(n))
    objs.append("<< /Type /Catalog /Pages 2 0 R >>")
    objs.append(f"<< /Type /Pages /Kids [{kids}] /Count {n} >>")
    objs.append("<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")
    for i, text in enumerate(pages):
        stream = f"BT /F1 12 Tf 72 720 Td ({text}) Tj ET"
        objs.append(
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            f"/Resources << /Font << /F1 3 0 R >> >> /Contents {5 + 2 * i} 0 R >>"
        )
        objs.append(f"<< /Length {len(stream)} >>\nstream\n{stream}\nendstream")
    out = b"%PDF-1.4\n"
    offsets = []
    for i, body in enumerate(objs, start=1):
        offsets.append(len(out))
        out += f"{i} 0 obj\n{body}\nendobj\n".encode("latin-1")
    xref = len(out)
    out += f"xref\n0 {len(objs) + 1}\n0000000000 65535 f \n".encode()
    for off in offsets:
        out += f"{off:010d} 00000 n \n".encode()
    out += f"trailer\n<< /Size {len(objs) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode()
    path.write_bytes(out)
    return path


def fake_config(tmp: Path, **overrides):
    base = dict(
        anthropic_api_key="test", claude_model="claude-sonnet-4-6",
        supervisor_email="prof@uw.edu", smtp_host="smtp.example.org", smtp_port=587,
        smtp_username="u", smtp_password="", oneoff_dir=tmp / "oneoff",
        audio_temp_dir=tmp / "audio", diarization_device="auto",
        torch_cpu_threads=2, whisper_cpu_threads=2, gpu_min_free_gib=3.0,
        gpu_cpu_fallback_when_low=True, low_priority_processing=False, gpu_yield_ms=0,
        transcribe_window_seconds=300, audio_sample_rate=16000,
    )
    base.update(overrides)
    return SimpleNamespace(**base)
