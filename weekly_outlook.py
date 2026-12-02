"""
Standalone entry point for the weekly outlook (intended for Windows Task
Scheduler, e.g. Sundays at 5pm).

Loads config, generates the cross-trainee weekly outlook with Claude, archives
it to the `outlooks/` folder, and emails it to the supervisor.

Run manually:
    conda activate meetingTracker
    python weekly_outlook.py
"""
import logging
import sys

from ai.weekly_outlook import WeeklyOutlookError, run_weekly_outlook
from config import load_config

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
)
logger = logging.getLogger("weekly_outlook")


def main() -> int:
    config = load_config()
    try:
        out_path = run_weekly_outlook(config, on_progress=lambda m: logger.info(m))
    except WeeklyOutlookError as e:
        logger.error("Weekly outlook failed: %s", e)
        return 1
    logger.info("Done. Outlook saved to %s", out_path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
