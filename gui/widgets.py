import re
import subprocess
import sys
import tkinter as tk
from tkinter import messagebox, scrolledtext, simpledialog, ttk
from typing import Optional

# Cross-platform font selection
if sys.platform == "win32":
    FONT_UI = "Segoe UI"
    FONT_MONO = "Consolas"
else:
    FONT_UI = "Helvetica Neue"
    FONT_MONO = "Menlo"


def open_path(path) -> None:
    """Open a file or folder in the system's default application."""
    try:
        if sys.platform == "win32":
            import os
            os.startfile(str(path))
        elif sys.platform == "darwin":
            subprocess.run(["open", str(path)], check=True)
        else:
            subprocess.run(["xdg-open", str(path)], check=True)
    except Exception as e:
        show_error("Cannot Open File", f"Could not open file:\n{e}")


def make_scrolled_text(parent, **kwargs) -> scrolledtext.ScrolledText:
    """Return a ScrolledText widget with sensible defaults."""
    defaults = dict(wrap=tk.WORD, font=(FONT_MONO, 11))
    defaults.update(kwargs)
    widget = scrolledtext.ScrolledText(parent, **defaults)
    return widget


def make_status_bar(parent) -> tk.Label:
    """Return a sunken label suitable for a bottom status bar."""
    label = tk.Label(
        parent,
        text="",
        anchor="w",
        relief=tk.FLAT,
        font=(FONT_UI, 10),
        bg="#EAECEE",
        fg="#5D6D7E",
        padx=10,
        pady=4,
    )
    return label


def show_error(title: str, message: str) -> None:
    messagebox.showerror(title, message)


def show_info(title: str, message: str) -> None:
    messagebox.showinfo(title, message)


def make_filled_button(parent, text, command, bg, fg="#FFFFFF",
                       font=None, padx=16, pady=8,
                       active_bg=None, disabled_bg="#BDC3C7") -> tk.Label:
    """
    A Label-based button that actually shows its background color on macOS.
    Returns the label. Call .enable()/.disable() to toggle interactivity.
    """
    _active_bg = active_bg or bg
    btn = tk.Label(
        parent, text=text, bg=bg, fg=fg,
        font=font or ("Helvetica Neue", 11),
        padx=padx, pady=pady, cursor="hand2",
    )
    btn._enabled = True
    btn._bg = bg
    btn._active_bg = _active_bg
    btn._disabled_bg = disabled_bg

    def on_enter(e):
        if btn._enabled:
            btn.config(bg=btn._active_bg)
    def on_leave(e):
        if btn._enabled:
            btn.config(bg=btn._bg)
    def on_click(e):
        if btn._enabled:
            command()

    btn.bind("<Button-1>", on_click)
    btn.bind("<Enter>", on_enter)
    btn.bind("<Leave>", on_leave)

    def enable():
        btn._enabled = True
        btn.config(bg=btn._bg, fg=fg, cursor="hand2")
    def disable():
        btn._enabled = False
        btn.config(bg=btn._disabled_bg, fg="#FFFFFF", cursor="arrow")

    btn.enable = enable
    btn.disable = disable
    # Like tk.Button.invoke(): run the command if enabled (used by tests).
    btn.invoke = lambda: command() if btn._enabled else None
    return btn


def make_link_button(parent, text, command, bg, fg="#A9CCE3", active_bg=None,
                     font=None) -> tk.Label:
    """A flat text button for dark headers. tk.Button can't be used there on macOS:
    Aqua draws a native white button and ignores bg, leaving pale text on white."""
    return make_filled_button(
        parent, text=text, command=command, bg=bg, fg=fg,
        active_bg=active_bg or bg, font=font or (FONT_UI, 11), padx=6, pady=2,
    )


def ask_string(title: str, prompt: str) -> Optional[str]:
    return simpledialog.askstring(title, prompt)


# ---------------------------------------------------------------------------
# Markdown renderer
# ---------------------------------------------------------------------------

_INLINE_RE = re.compile(r'\*\*\*(.+?)\*\*\*|\*\*(.+?)\*\*|\*(.+?)\*|`([^`]+)`')


def _configure_md_tags(widget, family: str, size: int) -> None:
    widget.tag_configure("h1",   font=(family, size + 7, "bold"), foreground="#1A252F", spacing1=12, spacing3=4)
    widget.tag_configure("h2",   font=(family, size + 3, "bold"), foreground="#2C3E50", spacing1=10, spacing3=2)
    widget.tag_configure("h3",   font=(family, size + 1, "bold"), foreground="#2C3E50", spacing1=8,  spacing3=1)
    widget.tag_configure("bold", font=(family, size, "bold"))
    widget.tag_configure("italic", font=(family, size, "italic"))
    widget.tag_configure("bold_italic", font=(family, size, "bold italic"))
    widget.tag_configure("code", font=(FONT_MONO, size - 1), background="#F0F0F0")
    widget.tag_configure("rule", foreground="#BDC3C7")
    widget.tag_configure("plain")


def _insert_inline(widget, text: str, base_tag: str) -> None:
    """Insert text, applying bold/italic/code tags to inline markup."""
    pos = 0
    for m in _INLINE_RE.finditer(text):
        if m.start() > pos:
            widget.insert(tk.END, text[pos:m.start()], base_tag)
        if m.group(1):
            widget.insert(tk.END, m.group(1), "bold_italic")
        elif m.group(2):
            widget.insert(tk.END, m.group(2), "bold")
        elif m.group(3):
            widget.insert(tk.END, m.group(3), "italic")
        elif m.group(4):
            widget.insert(tk.END, m.group(4), "code")
        pos = m.end()
    if pos < len(text):
        widget.insert(tk.END, text[pos:], base_tag)


def render_markdown(widget, text: str, font=(None, 11)) -> None:
    """
    Clear widget and render text as styled markdown.
    Handles: H1/H2/H3, **bold**, *italic*, `code`,
             - bullets, - [ ] checkboxes, indented variants, --- rules.
    font: (family, size) tuple; family defaults to FONT_UI if None.
    """
    family = font[0] or FONT_UI
    size = font[1]

    widget.config(state=tk.NORMAL)
    widget.delete("1.0", tk.END)
    _configure_md_tags(widget, family, size)

    lines = text.split("\n")
    for i, line in enumerate(lines):
        if i > 0:
            widget.insert(tk.END, "\n")

        if line.startswith("# "):
            _insert_inline(widget, line[2:], "h1")
        elif line.startswith("## "):
            _insert_inline(widget, line[3:], "h2")
        elif line.startswith("### "):
            _insert_inline(widget, line[4:], "h3")
        elif line.strip() and all(c in "-*_ " for c in line.strip()) and len(line.strip()) >= 3:
            # Horizontal rule
            widget.insert(tk.END, "─" * 60, "rule")
        elif re.match(r"^  - \[[ xX]\] ", line):
            # Indented checkbox
            checked = line[5] in "xX"
            widget.insert(tk.END, "    " + ("☑" if checked else "☐") + " ", "plain")
            _insert_inline(widget, line[10:], "plain")
        elif re.match(r"^- \[[ xX]\] ", line):
            # Checkbox
            checked = line[3] in "xX"
            widget.insert(tk.END, "  " + ("☑" if checked else "☐") + " ", "plain")
            _insert_inline(widget, line[6:], "plain")
        elif re.match(r"^  [-*] ", line):
            # Indented bullet
            widget.insert(tk.END, "    ◦ ", "plain")
            _insert_inline(widget, line[4:], "plain")
        elif re.match(r"^[-*] ", line):
            # Bullet
            widget.insert(tk.END, "  • ", "plain")
            _insert_inline(widget, line[2:], "plain")
        else:
            _insert_inline(widget, line, "plain")

    widget.config(state=tk.DISABLED)


def ask_yes_no(title: str, message: str) -> bool:
    return messagebox.askyesno(title, message)


def ask_retry(title: str, message: str) -> bool:
    """Modal error dialog with Retry / Cancel buttons. Returns True if Retry."""
    return messagebox.askretrycancel(title, message, icon=messagebox.ERROR)


def make_scrollable_frame(parent, bg: str = "#FFFFFF"):
    """
    Return (outer, inner): pack `outer` into your layout, add widgets to `inner`.
    `inner` scrolls vertically when its contents exceed the visible height.
    """
    outer = tk.Frame(parent, bg=bg)
    canvas = tk.Canvas(outer, bg=bg, highlightthickness=0)
    scrollbar = ttk.Scrollbar(outer, orient="vertical", command=canvas.yview)
    inner = tk.Frame(canvas, bg=bg)

    inner.bind(
        "<Configure>",
        lambda e: canvas.configure(scrollregion=canvas.bbox("all")),
    )
    window = canvas.create_window((0, 0), window=inner, anchor="nw")
    canvas.bind(
        "<Configure>",
        lambda e: canvas.itemconfigure(window, width=e.width),
    )
    canvas.configure(yscrollcommand=scrollbar.set)

    canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
    scrollbar.pack(side=tk.RIGHT, fill=tk.Y)

    # Wheel scrolling only while the pointer is over this widget.
    def _on_wheel(event):
        canvas.yview_scroll(int(-event.delta / 120), "units")
    inner.bind("<Enter>", lambda e: canvas.bind_all("<MouseWheel>", _on_wheel))
    inner.bind("<Leave>", lambda e: canvas.unbind_all("<MouseWheel>"))

    return outer, inner
