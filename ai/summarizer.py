import logging
from datetime import date
from typing import Optional

from ai.prompts import (
    NO_PREVIOUS_SUMMARY_PLACEHOLDER,
    NO_RESOLVED_ITEMS_PLACEHOLDER,
    ONEOFF_NO_ATTENDEES_PLACEHOLDER,
    ONEOFF_NO_CONTEXT_PLACEHOLDER,
    ONEOFF_NO_NOTES_PLACEHOLDER,
    ONEOFF_SUMMARY_SYSTEM_PROMPT,
    ONEOFF_SUMMARY_USER_TEMPLATE,
    SUMMARY_SYSTEM_PROMPT,
    SUMMARY_USER_PROMPT_TEMPLATE,
)
from config import Config
from storage.context_docs import render_inline_text
from storage.trainee import Trainee

logger = logging.getLogger(__name__)


class SummaryGenerationError(Exception):
    pass


def generate_summary(
    config: Config,
    trainee: Trainee,
    transcript_text: str,
    previous_summary_text: Optional[str] = None,
    profile_text: Optional[str] = None,
    meeting_date: Optional[str] = None,
    resolved_items: Optional[list[str]] = None,
) -> str:
    """
    Call the Anthropic API to generate a structured meeting summary.

    resolved_items: carried-forward action items the advisor ticked off as done
    in the pre-meeting review; these are excluded from the new section C.

    Returns the raw markdown string of the new summary.
    Raises SummaryGenerationError on API failure.
    """
    if meeting_date is None:
        meeting_date = date.today().isoformat()

    if resolved_items:
        resolved_items_text = "\n".join(f"- {item}" for item in resolved_items)
    else:
        resolved_items_text = NO_RESOLVED_ITEMS_PLACEHOLDER

    user_prompt = SUMMARY_USER_PROMPT_TEMPLATE.format(
        profile_text=profile_text or "(No profile available.)",
        previous_summary_text=previous_summary_text or NO_PREVIOUS_SUMMARY_PLACEHOLDER,
        resolved_items_text=resolved_items_text,
        transcript_text=transcript_text or "(No transcript content.)",
        trainee_name=trainee.name,
        date=meeting_date,
        weekday=_weekday(meeting_date),
    )

    logger.info(
        "Generating summary for %s (date=%s, transcript_len=%d chars, resolved_items=%d)",
        trainee.name, meeting_date, len(transcript_text or ""), len(resolved_items or []),
    )

    return _create_summary(config, SUMMARY_SYSTEM_PROMPT, user_prompt)


def _create_summary(config: Config, system: str, content, thinking: bool = False) -> str:
    """The one Claude call both summary kinds make. `content` is the user turn:
    a string, or a list of content blocks (documents first, then the prompt text)."""
    try:
        import anthropic
    except ImportError:
        raise SummaryGenerationError(
            "anthropic package is not installed. Run: pip install anthropic"
        )

    try:
        client = anthropic.Anthropic(api_key=config.anthropic_api_key)
        extra = {"thinking": {"type": "adaptive"}} if thinking else {}
        message = client.messages.create(
            model=config.claude_model,
            max_tokens=16384,
            system=system,
            messages=[{"role": "user", "content": content}],
            **extra,
        )
        result = "".join(b.text for b in message.content if b.type == "text")
        if message.stop_reason == "max_tokens":
            logger.warning(
                "Summary was truncated by max_tokens limit (stop_reason=max_tokens). "
                "Consider increasing max_tokens or shortening the transcript."
            )
        if not result.strip():
            raise SummaryGenerationError(
                f"Claude returned no text (stop_reason={message.stop_reason})."
            )
        logger.info(
            "Summary generated successfully (%d chars, stop_reason=%s, input_tokens=%s).",
            len(result), message.stop_reason, getattr(message.usage, "input_tokens", "?"),
        )
        return result
    except SummaryGenerationError:
        raise
    except Exception as e:
        logger.exception("Anthropic API call failed.")
        raise SummaryGenerationError(f"Failed to generate summary: {e}") from e


def _weekday(iso_date: str) -> str:
    """Weekday for a meeting date string, ignoring a same-day suffix ("2026-05-12b")."""
    try:
        return date.fromisoformat(iso_date[:10]).strftime("%A")
    except ValueError:
        return "weekday unknown"


def generate_oneoff_summary(
    config: Config,
    meeting,
    transcript_text: str,
    context=None,
) -> str:
    """
    Summary for a one-off meeting (storage.oneoff.OneOffMeeting). `context` is a
    storage.context_docs.LoadedContext: native PDF blocks go ahead of the prompt
    text, extracted text is inlined in it. Raises SummaryGenerationError.
    """
    details = meeting.details
    manifest_lines = list(context.manifest) if context else []
    if context and context.notes:
        manifest_lines += [f"(Note: {n})" for n in context.notes]
    user_prompt = ONEOFF_SUMMARY_USER_TEMPLATE.format(
        meeting_name=details.name,
        date=details.date,
        weekday=_weekday(details.date),
        attendees=", ".join(details.attendees) or ONEOFF_NO_ATTENDEES_PLACEHOLDER,
        notes=details.notes.strip() or ONEOFF_NO_NOTES_PLACEHOLDER,
        context_manifest=(
            "\n".join(f"- {line}" for line in manifest_lines)
            or ONEOFF_NO_CONTEXT_PLACEHOLDER
        ),
        context_text=render_inline_text(context) if context else "",
        transcript_text=transcript_text or "(No transcript content.)",
    )

    blocks = list(context.blocks) if context else []
    content = blocks + [{"type": "text", "text": user_prompt}] if blocks else user_prompt

    logger.info(
        "Generating one-off summary for '%s' (date=%s, transcript_len=%d chars, "
        "native_docs=%d, text_docs=%d)",
        details.name, details.date, len(transcript_text or ""),
        len(blocks), len(context.texts) if context else 0,
    )
    # Thinking on: mapping several generic speaker labels to attendees is a small
    # logic puzzle, and without it Claude swapped two speakers in testing.
    return _create_summary(config, ONEOFF_SUMMARY_SYSTEM_PROMPT, content, thinking=True)
