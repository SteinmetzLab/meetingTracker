"""
Weekly outlook: a cross-trainee digest for the professor.

Gathers the most recent meeting summary and profile for every trainee, sends
them to Claude in one query, and produces a concise weekly outlook covering the
professor's own action items, cross-trainee collaboration opportunities, a
vision-level critical take, and long-term support needs. The result is saved to
disk and emailed to the supervisor.

Shared by the standalone `weekly_outlook.py` entry point (Windows Task Scheduler)
and the in-app "Weekly Outlook" button.
"""
import logging
import re
from datetime import date
from pathlib import Path
from typing import Callable, Optional

from ai.prompts import (
    NO_TRAINEE_DATA_PLACEHOLDER,
    WEEKLY_OUTLOOK_SYSTEM_PROMPT,
    WEEKLY_OUTLOOK_TRAINEE_BLOCK,
    WEEKLY_OUTLOOK_USER_TEMPLATE,
)
from config import Config
from notifications.emailer import EmailError, send_email
from storage.file_io import read_text, write_text
from storage.trainee import Trainee, list_trainees

logger = logging.getLogger(__name__)

_LEADING_DATE_RE = re.compile(r"^(\d{4}-\d{2}-\d{2})")


class WeeklyOutlookError(Exception):
    pass


def _meeting_date_and_age(summary_path: Path, today: date) -> tuple[str, str]:
    """Parse the meeting date from a summary filename and describe its age."""
    m = _LEADING_DATE_RE.match(summary_path.name)
    if not m:
        return "unknown date", "age unknown"
    date_str = m.group(1)
    try:
        meeting_day = date.fromisoformat(date_str)
    except ValueError:
        return date_str, "age unknown"

    days = (today - meeting_day).days
    if days <= 0:
        age = "today"
    elif days == 1:
        age = "yesterday"
    elif days < 14:
        age = f"{days} days ago"
    else:
        age = f"{days // 7} weeks ago"
    return date_str, age


def _build_trainee_block(trainee: Trainee, today: date) -> str:
    profile_text = read_text(trainee.profile_path).strip() or "(No profile available.)"
    latest = trainee.latest_summary()
    if latest is None:
        return WEEKLY_OUTLOOK_TRAINEE_BLOCK.format(
            name=trainee.name,
            meeting_date="none on record",
            age="never",
            profile_text=profile_text,
            summary_text=NO_TRAINEE_DATA_PLACEHOLDER,
        )
    date_str, age = _meeting_date_and_age(latest, today)
    summary_text = read_text(latest).strip() or NO_TRAINEE_DATA_PLACEHOLDER
    return WEEKLY_OUTLOOK_TRAINEE_BLOCK.format(
        name=trainee.name,
        meeting_date=date_str,
        age=age,
        profile_text=profile_text,
        summary_text=summary_text,
    )


def generate_weekly_outlook(
    config: Config,
    on_progress: Optional[Callable[[str], None]] = None,
) -> str:
    """
    Build the cross-trainee prompt and call Claude. Returns the outlook markdown.
    Raises WeeklyOutlookError on no trainees or API failure.
    """
    def progress(msg: str) -> None:
        logger.info(msg)
        if on_progress:
            on_progress(msg)

    try:
        import anthropic
    except ImportError:
        raise WeeklyOutlookError(
            "anthropic package is not installed. Run: pip install anthropic"
        )

    today = date.today()
    trainees = [t for t in list_trainees(config.trainees_dir) if not t.is_retired]
    if not trainees:
        raise WeeklyOutlookError(
            f"No active (non-retired) trainees found in {config.trainees_dir}."
        )

    progress(f"Gathering summaries for {len(trainees)} trainees...")
    blocks = [_build_trainee_block(t, today) for t in trainees]
    trainee_blocks = "\n---\n\n".join(blocks)

    user_prompt = WEEKLY_OUTLOOK_USER_TEMPLATE.format(
        date=today.isoformat(),
        trainee_blocks=trainee_blocks,
    )

    progress("Generating weekly outlook with Claude...")
    logger.info(
        "Weekly outlook prompt built (trainees=%d, prompt_len=%d chars).",
        len(trainees), len(user_prompt),
    )
    try:
        client = anthropic.Anthropic(api_key=config.anthropic_api_key)
        message = client.messages.create(
            model=config.claude_model,
            max_tokens=8192,
            system=WEEKLY_OUTLOOK_SYSTEM_PROMPT,
            messages=[{"role": "user", "content": user_prompt}],
        )
        result = message.content[0].text
        if message.stop_reason == "max_tokens":
            logger.warning("Weekly outlook truncated by max_tokens limit.")
        logger.info(
            "Weekly outlook generated (%d chars, stop_reason=%s).",
            len(result), message.stop_reason,
        )
        return result
    except Exception as e:
        logger.exception("Anthropic API call failed for weekly outlook.")
        raise WeeklyOutlookError(f"Failed to generate weekly outlook: {e}") from e


def outlooks_dir(config: Config) -> Path:
    """Directory where weekly outlook markdown files are archived."""
    return config.trainees_dir.parent / "outlooks"


def run_weekly_outlook(
    config: Config,
    on_progress: Optional[Callable[[str], None]] = None,
    send: bool = True,
) -> Path:
    """
    Generate the outlook, archive it to disk, and (if send) email it to the
    supervisor. Returns the path to the saved markdown file.

    Generation failure raises WeeklyOutlookError. Email failure is logged but
    does not abort — the saved file is still returned.
    """
    def progress(msg: str) -> None:
        logger.info(msg)
        if on_progress:
            on_progress(msg)

    outlook_md = generate_weekly_outlook(config, on_progress=on_progress)

    today_str = date.today().isoformat()
    out_path = outlooks_dir(config) / f"{today_str}_Weekly_Outlook.md"
    write_text(out_path, outlook_md)
    progress(f"Saved outlook to {out_path.name}.")

    if send:
        try:
            send_email(
                config=config,
                subject=f"Weekly Outlook — {today_str}",
                body_markdown=outlook_md,
                recipients=[config.supervisor_email],
                attachments=[out_path],
            )
            progress("Weekly outlook emailed.")
        except EmailError as e:
            logger.warning("Weekly outlook email failed: %s", e)
            progress(f"Email failed: {e}")
        except Exception:
            logger.exception("Unexpected error emailing weekly outlook.")
            progress("Email failed (see log).")

    return out_path
