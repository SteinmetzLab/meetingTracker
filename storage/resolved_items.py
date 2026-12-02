"""
Per-trainee record of which carried action items have been ticked off.

Action items used to be tickable only during a meeting: the meeting screen showed
last summary's items, and the ticks were snapshotted at "End Meeting" and passed to
the summarizer so they would be dropped from the new section C. Anything ticked
between meetings had nowhere to live, so closing the app lost it.

This stores the ticks in the trainee's own folder, so they survive restarts and are
picked up by whichever screen asks next. Written on every toggle — the file is tiny
and losing a tick to a crash would be more annoying than the write cost.

Keying: an item's ID token (`2026-05-12b.3`) when it has one. Older summaries
predate IDs, so those fall back to a hash of the normalised text — stable enough to
survive Claude copying the item forward verbatim, which is what the summary prompt
instructs it to do.
"""
import hashlib
import json
import logging
import re
from datetime import datetime
from pathlib import Path
from typing import Iterable, Optional

from storage.file_io import ActionItem

logger = logging.getLogger(__name__)

_FILENAME = "resolved_items.json"
_WS_RE = re.compile(r"\s+")


def item_key(item: ActionItem) -> str:
    """Stable identity for an action item across summaries."""
    if item.item_id:
        return item.item_id
    normalised = _WS_RE.sub(" ", item.text.replace("**", "").strip().lower())
    return "text:" + hashlib.sha1(normalised.encode("utf-8")).hexdigest()[:16]


class ResolvedItemStore:
    """Loads once on construction; each mutation rewrites the file."""

    def __init__(self, trainee):
        self._path: Path = trainee.folder / _FILENAME
        self._resolved: dict[str, dict] = {}
        self._load()

    @property
    def path(self) -> Path:
        return self._path

    def _load(self) -> None:
        if not self._path.exists():
            return
        try:
            data = json.loads(self._path.read_text(encoding="utf-8"))
            resolved = data.get("resolved", {})
            if isinstance(resolved, dict):
                self._resolved = {k: v for k, v in resolved.items() if isinstance(v, dict)}
        except Exception:
            # A corrupt file must not block a meeting; start clean and move on.
            logger.exception("Could not read %s; treating as empty.", self._path)
            self._resolved = {}

    def _save(self) -> None:
        try:
            self._path.write_text(
                json.dumps({"resolved": self._resolved}, indent=2) + "\n",
                encoding="utf-8",
            )
        except Exception:
            logger.exception("Could not write %s.", self._path)

    def is_resolved(self, item: ActionItem) -> bool:
        return item_key(item) in self._resolved

    def set_resolved(self, item: ActionItem, resolved: bool) -> None:
        key = item_key(item)
        if resolved:
            self._resolved[key] = {
                "text": item.text,
                "item_id": item.item_id,
                "at": datetime.now().isoformat(timespec="seconds"),
            }
        else:
            self._resolved.pop(key, None)
        self._save()

    def resolved_labels(self, items: Iterable[ActionItem]) -> list[str]:
        """
        The subset of `items` already ticked, formatted for the summary prompt —
        the same `"<id>: <text>"` shape the meeting screen produces.
        """
        out = []
        for item in items:
            if self.is_resolved(item):
                out.append(f"{item.item_id}: {item.text}" if item.item_id else item.text)
        return out

    def prune(self, live_items: Iterable[ActionItem]) -> None:
        """
        Drop ticks for items no longer carried forward.

        Once a summary omits a resolved item, its tick is dead weight. Pruning
        against the current carried set keeps the file from growing without bound,
        and is safe because an item that reappears can simply be ticked again.
        """
        live = {item_key(i) for i in live_items}
        stale = [k for k in self._resolved if k not in live]
        if stale:
            for k in stale:
                del self._resolved[k]
            logger.info("Pruned %d stale resolved-item tick(s) from %s.",
                        len(stale), self._path.name)
            self._save()


def all_items(groups) -> list[ActionItem]:
    """Flatten ActionItemGroups into a single item list."""
    return [item for group in groups for item in group.items]
