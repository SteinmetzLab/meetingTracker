import logging
import mimetypes
import smtplib
import ssl
from email.mime.base import MIMEBase
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from email import encoders
from pathlib import Path
from typing import Iterable, Optional

logger = logging.getLogger(__name__)


class EmailError(Exception):
    pass


_HTML_WRAPPER = """\
<!DOCTYPE html>
<html><head><meta charset="utf-8">
<style>
  body {{ font-family: -apple-system, Segoe UI, sans-serif; font-size: 14px;
          color: #1c2833; line-height: 1.5; max-width: 780px; }}
  h1 {{ font-size: 20px; border-bottom: 2px solid #ccc; padding-bottom: 4px; }}
  h2 {{ font-size: 17px; margin-top: 24px; color: #2c3e50; }}
  h3 {{ font-size: 15px; color: #2c3e50; }}
  code {{ background: #f4f4f4; padding: 1px 4px; border-radius: 3px; }}
  pre  {{ background: #f4f4f4; padding: 8px; border-radius: 4px; overflow-x: auto; }}
  ul   {{ padding-left: 22px; }}
  li   {{ margin: 2px 0; }}
  hr   {{ border: none; border-top: 1px solid #ddd; margin: 18px 0; }}
</style></head>
<body>
{body}
</body></html>"""


def _markdown_to_html(md_text: str) -> str:
    """Render markdown as HTML. Returns a full HTML document."""
    import markdown as md_lib
    html_body = md_lib.markdown(
        md_text,
        extensions=["extra", "sane_lists", "nl2br"],
    )
    return _HTML_WRAPPER.format(body=html_body)


def send_email(
    config,
    subject: str,
    body_markdown: str,
    recipients: Iterable[str],
    attachments: Optional[Iterable[Path]] = None,
) -> None:
    """
    Generic SMTP send. Body is multipart/alternative (plain text + HTML
    rendered from the markdown source); any paths in `attachments` are
    attached (missing paths silently skipped).

    Silently skips entirely if smtp_host is not configured or no recipient
    has a valid address. Raises EmailError if SMTP is configured but sending
    fails.
    """
    smtp_host: str = getattr(config, "smtp_host", "") or ""
    if not smtp_host:
        logger.debug("smtp_host not configured; skipping email.")
        return

    smtp_port: int = getattr(config, "smtp_port", 587)
    smtp_user: str = getattr(config, "smtp_username", "") or ""

    # Prefer keyring (Windows Credential Manager) over plain-text config value
    smtp_pass: str = ""
    try:
        import keyring
        smtp_pass = keyring.get_password("meetingTracker_smtp", smtp_user) or ""
    except Exception:
        pass
    if not smtp_pass:
        smtp_pass = getattr(config, "smtp_password", "") or ""

    if smtp_user and not smtp_pass:
        raise EmailError(
            f"no SMTP password for {smtp_user}: set it in the system keyring "
            "(service 'meetingTracker_smtp'; see CLAUDE.md)"
        )

    recipients = [r for r in (recipients or []) if r and "@" in r]
    if not recipients:
        logger.debug("No valid email recipients; skipping email.")
        return

    # Outer container: mixed (body + attachments). The body is itself an
    # alternative (plain + HTML) part.
    outer = MIMEMultipart("mixed")
    outer["Subject"] = subject
    outer["From"] = smtp_user
    outer["To"] = ", ".join(recipients)

    body = MIMEMultipart("alternative")
    body.attach(MIMEText(body_markdown, "plain", "utf-8"))
    try:
        html = _markdown_to_html(body_markdown)
        body.attach(MIMEText(html, "html", "utf-8"))
    except Exception:
        logger.exception("Markdown→HTML render failed; sending plain-text only.")
    outer.attach(body)

    for path in attachments or []:
        if not path or not Path(path).exists():
            continue
        try:
            data = Path(path).read_bytes()
            ctype, _ = mimetypes.guess_type(str(path))
            maintype, subtype = (ctype.split("/", 1) if ctype else ("application", "octet-stream"))
            part = MIMEBase(maintype, subtype)
            part.set_payload(data)
            encoders.encode_base64(part)
            part.add_header(
                "Content-Disposition", "attachment", filename=Path(path).name,
            )
            outer.attach(part)
        except Exception:
            logger.exception("Failed to attach %s", path)

    context = ssl.create_default_context()
    try:
        with smtplib.SMTP(smtp_host, smtp_port, timeout=30) as server:
            server.ehlo()
            server.starttls(context=context)
            server.ehlo()
            if smtp_user and smtp_pass:
                server.login(smtp_user, smtp_pass)
            server.sendmail(smtp_user, recipients, outer.as_string())
        logger.info("Email sent to: %s", ", ".join(recipients))
    except Exception as e:
        raise EmailError(f"SMTP send failed: {e}") from e


def send_summary_email(
    config,
    trainee_name: str,
    trainee_email: str,
    supervisor_email: str,
    meeting_date: str,
    summary_text: str,
    attachments: Optional[Iterable[Path]] = None,
) -> None:
    """
    Send the meeting summary to trainee and/or supervisor via SMTP.

    Silently skips entirely if smtp_host is not configured.
    Raises EmailError if SMTP is configured but sending fails.
    """
    send_email(
        config=config,
        subject=f"Meeting Summary: {trainee_name} — {meeting_date}",
        body_markdown=summary_text,
        recipients=[trainee_email, supervisor_email],
        attachments=attachments,
    )
