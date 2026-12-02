import logging
import os
import sys
import tkinter as tk
from tkinter import messagebox

# Suppress HuggingFace symlink warning on Windows (cosmetic only — caching still works)
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

# Configure logging — write to file when running without a console (pythonw)
_log_file = os.path.join(os.path.dirname(__file__), "meetingtracker.log")
_handlers: list[logging.Handler] = [logging.FileHandler(_log_file, encoding="utf-8")]
if sys.stdout and sys.stdout.isatty():
    _handlers.append(logging.StreamHandler(sys.stdout))
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
    datefmt="%H:%M:%S",
    handlers=_handlers,
)

from config import ConfigError, load_config

# Cap the OpenMP/MKL pools BEFORE the imports below pull in torch or
# ctranslate2 — once either has initialised its thread pool, these are fixed for
# the life of the process. Left at their defaults they claim every logical core,
# which starves the desktop on an 8-core part while a meeting is processed.
# A bad config is reported properly by main(); fall back to a safe cap here.
try:
    _threads = str(max(1, load_config().torch_cpu_threads))
except Exception:
    _threads = "4"
for _var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_var, _threads)

from gui.app import MeetingTrackerApp
from gui.trainee_list_screen import TraineeListScreen


def main() -> None:
    # Must create a Tk root before showing any messagebox
    try:
        config = load_config()
    except ConfigError as e:
        root = tk.Tk()
        root.withdraw()
        messagebox.showerror("Configuration Error", str(e))
        root.destroy()
        sys.exit(1)

    app = MeetingTrackerApp(config)
    app.show_screen(TraineeListScreen)
    app.mainloop()


if __name__ == "__main__":
    main()
