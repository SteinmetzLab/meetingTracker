"""
Durable lab-knowledge extraction: a second, independent Claude call over the same
transcript that harvests reusable facts about how the lab works.

Separate from the summary on purpose. The summary prompt is brevity-biased; this one
is inclusion-biased, and mixing the two objectives in one call makes them compete.
Keeping it separate also means a failure here never touches the summary or the
email, and the prompt can be re-run over an old transcript on its own.

Output goes to `lab_knowledge/{date_str}_{Name}_LabKnowledge.md` — one file per
meeting, so each fact carries its provenance (who said it, and when it was true).
The intended consumer is an AI answering lab questions later, not a human reader.
"""
import logging
from datetime import date
from pathlib import Path
from typing import Optional

from ai.prompts import (
    LAB_KNOWLEDGE_SENTINEL,
    LAB_KNOWLEDGE_SYSTEM_PROMPT,
    LAB_KNOWLEDGE_USER_TEMPLATE,
)
from config import Config
from storage.trainee import Trainee

logger = logging.getLogger(__name__)

# Generous relative to a bullet list, but a long meeting can legitimately yield a
# lot of facts and the prompt is deliberately inclusion-biased.
MAX_TOKENS = 8192

# Below this there is no meaningful conversation to mine (e.g. a mic-check-only
# fallback transcript), and the call would just burn tokens.
_MIN_TRANSCRIPT_CHARS = 400


class LabKnowledgeError(Exception):
    pass


def knowledge_path(config: Config, trainee: Trainee, date_str: str) -> Path:
    safe_name = trainee.name.replace(" ", "_")
    return config.lab_knowledge_dir / f"{date_str}_{safe_name}_LabKnowledge.md"


def extract_lab_knowledge(
    config: Config,
    trainee: Trainee,
    transcript_text: str,
    meeting_date: Optional[str] = None,
) -> Optional[str]:
    """
    Ask Claude for the reusable lab facts in this transcript.

    Returns the markdown bullet list, or None when the transcript holds nothing
    reusable (the model answers with a sentinel, which many meetings legitimately
    produce). Raises LabKnowledgeError on API failure.
    """
    try:
        import anthropic
    except ImportError:
        raise LabKnowledgeError(
            "anthropic package is not installed. Run: pip install anthropic"
        )

    if not transcript_text or len(transcript_text.strip()) < _MIN_TRANSCRIPT_CHARS:
        logger.info(
            "Transcript too short (%d chars) for lab-knowledge extraction; skipping.",
            len(transcript_text or ""),
        )
        return None

    if meeting_date is None:
        meeting_date = date.today().isoformat()

    # Falls back to the shared summary model unless a dedicated one is configured.
    model = config.lab_knowledge_model or config.claude_model

    user_prompt = LAB_KNOWLEDGE_USER_TEMPLATE.format(
        trainee_name=trainee.name,
        date=meeting_date,
        transcript_text=transcript_text,
    )

    logger.info(
        "Extracting lab knowledge for %s (date=%s, model=%s, transcript_len=%d chars)",
        trainee.name, meeting_date, model, len(transcript_text),
    )

    try:
        client = anthropic.Anthropic(api_key=config.anthropic_api_key)
        message = client.messages.create(
            model=model,
            max_tokens=MAX_TOKENS,
            system=LAB_KNOWLEDGE_SYSTEM_PROMPT,
            messages=[{"role": "user", "content": user_prompt}],
        )
        result = message.content[0].text.strip()
        if message.stop_reason == "max_tokens":
            logger.warning(
                "Lab-knowledge extraction hit max_tokens; the list may be truncated."
            )
    except Exception as e:
        logger.exception("Lab-knowledge API call failed.")
        raise LabKnowledgeError(f"Failed to extract lab knowledge: {e}") from e

    if _is_empty_result(result):
        logger.info("No reusable lab knowledge found for %s.", trainee.name)
        return None

    bullets = _keep_bullets(result)
    if not bullets:
        logger.info("Lab-knowledge result had no bullet lines; treating as empty.")
        return None

    logger.info("Extracted %d lab-knowledge bullet(s).", len(bullets.splitlines()))
    return bullets


def _is_empty_result(result: str) -> bool:
    """True when the model reported nothing reusable. Tolerant of the sentinel
    arriving with punctuation or surrounding formatting."""
    if not result:
        return True
    stripped = result.strip().strip("`*_.# ")
    return stripped.upper() == LAB_KNOWLEDGE_SENTINEL


def _keep_bullets(result: str) -> str:
    """
    Drop anything that isn't a bullet.

    The prompt asks for a bare list, but a stray preamble or trailing header would
    otherwise be written into a file whose only reader is another model. Cheap
    insurance against polluting the knowledge base with commentary.
    """
    lines = [ln.rstrip() for ln in result.splitlines()]
    return "\n".join(ln for ln in lines if ln.lstrip().startswith(("-", "*", "•")))


def write_lab_knowledge(
    config: Config,
    trainee: Trainee,
    date_str: str,
    bullets: str,
) -> Path:
    """Write the bullet list with a provenance header. Returns the path."""
    path = knowledge_path(config, trainee, date_str)
    path.parent.mkdir(parents=True, exist_ok=True)
    header = f"# Lab Knowledge — from meeting with {trainee.name}, {date_str}\n\n"
    path.write_text(header + bullets.rstrip() + "\n", encoding="utf-8")
    logger.info("Wrote lab knowledge to %s", path)
    return path
