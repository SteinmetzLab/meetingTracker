"""
The carried-action-item checklist, shared by the meeting screen and the trainee
detail screen so both render and persist ticks identically.

Ticks are written to the trainee's `resolved_items.json` the moment a box changes
(see storage/resolved_items.py), so checking something off between meetings survives
closing the app. The meeting screen reads the same store to pre-tick its list, then
unions those ticks with any made during the meeting.
"""
import logging
import tkinter as tk
from typing import Callable, Optional

from gui.widgets import FONT_UI, make_scrollable_frame
from storage.file_io import ActionItem, extract_carried_action_items
from storage.resolved_items import ResolvedItemStore, all_items

logger = logging.getLogger(__name__)

EMPTY_MESSAGE = "(No action items from a previous meeting.)"


def build_checklist(
    tab: tk.Frame,
    trainee,
    summary_text: str,
    store: ResolvedItemStore,
    hint: str,
    on_toggle: Optional[Callable[[], None]] = None,
) -> list[tuple[ActionItem, tk.BooleanVar]]:
    """
    Fill `tab` with the grouped checklist and return [(item, var), ...].

    Boxes start ticked for anything already in `store`. Every toggle writes through
    immediately, so there is no save step and no way to lose a tick by navigating
    away.
    """
    groups = extract_carried_action_items(summary_text) if summary_text else []
    items = all_items(groups)

    # Ticks for items that are no longer carried forward are dead weight.
    store.prune(items)

    if not groups:
        tk.Label(
            tab, text=EMPTY_MESSAGE,
            font=(FONT_UI, 11), bg="white", fg="#7F8C8D", anchor="w",
        ).pack(fill=tk.X, padx=16, pady=16)
        return []

    tk.Label(
        tab, text=hint,
        font=(FONT_UI, 9), bg="white", fg="#7F8C8D",
        anchor="w", justify="left", wraplength=820,
    ).pack(fill=tk.X, padx=12, pady=(8, 2))

    outer, item_list = make_scrollable_frame(tab, bg="white")
    outer.pack(fill=tk.BOTH, expand=True, padx=4, pady=(0, 4))

    pairs: list[tuple[ActionItem, tk.BooleanVar]] = []
    for group in groups:
        tk.Label(
            item_list, text=group.header,
            font=(FONT_UI, 11, "bold"), bg="white", fg="#2C3E50", anchor="w",
        ).pack(fill=tk.X, padx=8, pady=(10, 2))

        for item in group.items:
            var = tk.BooleanVar(value=store.is_resolved(item))
            label = item.text.replace("**", "")
            if item.item_id:
                label = f"[{item.item_id}]  {label}"

            def make_handler(it=item, v=var):
                def handler() -> None:
                    store.set_resolved(it, bool(v.get()))
                    if on_toggle:
                        on_toggle()
                return handler

            cb = tk.Checkbutton(
                item_list, text=label, variable=var, command=make_handler(),
                font=(FONT_UI, 10),
                bg="white", fg="#1C2833",
                activebackground="white", activeforeground="#1C2833",
                anchor="w", justify="left", wraplength=760,
                borderwidth=0, highlightthickness=0,
                padx=20, pady=2,
            )
            cb.pack(fill=tk.X, anchor="w")
            pairs.append((item, var))

    return pairs
