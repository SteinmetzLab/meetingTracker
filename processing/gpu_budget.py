"""
GPU/CPU budgeting, so post-meeting processing stops taking the whole desktop
down with it.

The Titan V in this machine is the compute GPU *and* the display adapter, and
~30 always-on desktop apps (Chrome, Teams, Slack, Spotify, ...) hold VRAM for
compositing. When a CUDA allocation can't be satisfied on Windows, the WDDM
driver does not raise an out-of-memory error — it evicts and pages GPU memory
over PCIe, which locks up the entire desktop for minutes. Every knob here exists
to stay on the safe side of that cliff:

- GPU_LOCK: one global lock, so Whisper and pyannote never occupy the GPU at once.
- apply_cpu_limits(): caps torch's thread pool. This is an 8-core 2.1 GHz Xeon;
  torch's "use every core" default leaves nothing for the UI.
- apply_vram_cap(): a hard ceiling on torch's share of the card, derived from
  what is *actually* free right now. Over the cap, torch raises a catchable
  OutOfMemoryError instead of triggering the WDDM paging freeze.
- plan_device(): drops to CPU when free VRAM is critically low — slow, but the
  machine stays usable and the log says why.
- low_priority(): below-normal process priority for the duration of the heavy
  phase, so the desktop wins every scheduling contest.
- yield_gpu(): a short pause between per-segment transcriptions, giving the
  display driver time slices it would otherwise never get.

Nothing here imports torch at module scope — torch is loaded lazily so the GUI
starts fast.
"""
import contextlib
import ctypes
import logging
import threading
import time

logger = logging.getLogger(__name__)

# Held for the duration of any GPU compute (Whisper transcribe, pyannote
# diarize). Re-entrant: the pipeline may take it around a phase that itself
# calls a locking helper.
GPU_LOCK = threading.RLock()

_BELOW_NORMAL_PRIORITY_CLASS = 0x00004000
_NORMAL_PRIORITY_CLASS = 0x00000020

_BYTES_PER_GIB = 1024 ** 3

_cpu_limits_applied = False


def _torch():
    """Import torch on demand. Returns None if unavailable."""
    try:
        import torch
        return torch
    except Exception:
        logger.warning("torch unavailable; GPU budgeting is a no-op.")
        return None


def apply_cpu_limits(config) -> None:
    """
    Cap torch's intra-op thread pool. Idempotent — safe to call from every
    entry point. ctranslate2 is capped separately via WhisperModel(cpu_threads=).
    """
    global _cpu_limits_applied
    if _cpu_limits_applied:
        return
    torch = _torch()
    if torch is None:
        return
    n = max(1, int(config.torch_cpu_threads))
    try:
        torch.set_num_threads(n)
        # Inter-op pool can only be set before any parallel work has run; a
        # RuntimeError here just means it is already fixed, which is harmless.
        try:
            torch.set_num_interop_threads(max(1, n // 2))
        except RuntimeError:
            pass
        _cpu_limits_applied = True
        logger.info("Capped torch to %d compute threads.", n)
    except Exception:
        logger.exception("Could not cap torch thread count.")


def vram_free_total_gib() -> tuple[float, float]:
    """
    (free, total) VRAM in GiB, as seen by the driver — so it accounts for other
    processes on the card, not just ours. Returns (0.0, 0.0) if unavailable.
    """
    torch = _torch()
    if torch is None or not torch.cuda.is_available():
        return 0.0, 0.0
    try:
        free, total = torch.cuda.mem_get_info()
        return free / _BYTES_PER_GIB, total / _BYTES_PER_GIB
    except Exception:
        logger.exception("Could not query VRAM.")
        return 0.0, 0.0


def log_vram(tag: str) -> None:
    free, total = vram_free_total_gib()
    if total:
        logger.info("VRAM [%s]: %.2f GiB free of %.2f GiB.", tag, free, total)


def apply_vram_cap(config) -> None:
    """
    Hard-cap torch's allocations at the smaller of `gpu_memory_fraction` and
    what is genuinely free right now (with headroom left for the desktop).

    The fraction is relative to *total* card memory, so a static value is not
    enough on a shared display GPU: if other apps have eaten 10 of 12 GiB, a
    0.30 cap still authorises 3.6 GiB and walks straight into WDDM paging.
    Deriving it from free memory each run is what makes the cap real.
    """
    torch = _torch()
    if torch is None or not torch.cuda.is_available():
        return
    free_gib, total_gib = vram_free_total_gib()
    if not total_gib:
        return

    headroom = float(config.gpu_headroom_gib)
    usable_gib = max(0.0, free_gib - headroom)
    fraction = min(float(config.gpu_memory_fraction), usable_gib / total_gib)
    fraction = max(0.05, min(fraction, 0.95))

    try:
        torch.cuda.set_per_process_memory_fraction(fraction)
        logger.info(
            "Capped torch VRAM at %.0f%% of card (%.2f GiB); %.2f GiB free, "
            "%.2f GiB reserved as desktop headroom.",
            fraction * 100, fraction * total_gib, free_gib, headroom,
        )
    except Exception:
        logger.exception("Could not set torch VRAM cap.")


def forced_device(config) -> str:
    """The device named by `diarization_device`, or "" when it is "auto"."""
    dev = str(getattr(config, "diarization_device", "auto") or "auto").lower()
    return "" if dev == "auto" else dev


def plan_device(config) -> str:
    """
    Choose "cuda" or "cpu" for this run based on VRAM actually available — unless
    `diarization_device` forces one (the Mac: no CUDA; "cpu" or "mps").

    Below `gpu_min_free_gib` there is not enough room for the diarization model
    plus the desktop's compositing needs, and pushing on anyway is what causes
    the multi-minute freeze. CPU is far slower but leaves the machine usable.
    """
    forced = forced_device(config)
    if forced:
        return forced
    torch = _torch()
    if torch is None or not torch.cuda.is_available():
        return "cpu"
    free_gib, total_gib = vram_free_total_gib()
    if not total_gib:
        return "cuda"

    if free_gib < float(config.gpu_min_free_gib):
        if config.gpu_cpu_fallback_when_low:
            logger.warning(
                "Only %.2f GiB VRAM free (need %.2f GiB) — running on CPU to "
                "avoid freezing the desktop. Close GPU-heavy apps, or check for "
                "a leftover meetingTracker process, then retry for GPU speed.",
                free_gib, float(config.gpu_min_free_gib),
            )
            return "cpu"
        logger.warning(
            "Only %.2f GiB VRAM free (need %.2f GiB) but CPU fallback is "
            "disabled — proceeding on GPU; the desktop may stall.",
            free_gib, float(config.gpu_min_free_gib),
        )
    return "cuda"


def release_torch_cache() -> None:
    """Return torch's cached VRAM blocks to the driver so other apps can use them."""
    torch = _torch()
    if torch is None:
        return
    mps = getattr(torch.backends, "mps", None)
    if mps is not None and mps.is_available():
        try:
            torch.mps.empty_cache()   # the Mac: unified memory, but still a cache
        except Exception:
            logger.exception("Could not release torch MPS cache.")
    if not torch.cuda.is_available():
        return
    try:
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()
    except Exception:
        logger.exception("Could not release torch CUDA cache.")


def yield_gpu(config) -> None:
    """
    Brief pause so the display driver gets a time slice between our kernels.
    Costs a few seconds spread over a long meeting; buys a responsive desktop.
    """
    ms = int(config.gpu_yield_ms)
    if ms > 0:
        time.sleep(ms / 1000.0)


def _kernel32():
    """
    kernel32 with explicit signatures, or None off Windows.

    The argtypes matter: GetCurrentProcess returns a 64-bit HANDLE, and letting
    ctypes default it to c_int truncates the pseudo-handle so both priority calls
    fail silently, returning 0.
    """
    if not hasattr(ctypes, "windll"):
        return None
    k32 = ctypes.windll.kernel32
    k32.GetCurrentProcess.restype = ctypes.c_void_p
    k32.GetCurrentProcess.argtypes = []
    k32.GetPriorityClass.restype = ctypes.c_uint32
    k32.GetPriorityClass.argtypes = [ctypes.c_void_p]
    k32.SetPriorityClass.restype = ctypes.c_bool
    k32.SetPriorityClass.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
    return k32


@contextlib.contextmanager
def low_priority(config):
    """
    Run the enclosed block at below-normal process priority, restoring the
    previous class on the way out.

    This lowers the GUI thread too — deliberately. The app's status bar updating
    a beat late is a fair trade for a mouse cursor that still moves.
    """
    k32 = _kernel32() if config.low_priority_processing else None
    if k32 is None:
        yield
        return

    handle = k32.GetCurrentProcess()
    previous = 0
    try:
        previous = k32.GetPriorityClass(handle)
        if k32.SetPriorityClass(handle, _BELOW_NORMAL_PRIORITY_CLASS):
            logger.info(
                "Process priority lowered to below-normal (was 0x%X) for processing.",
                previous,
            )
        else:
            previous = 0
    except Exception:
        logger.exception("Could not lower process priority.")
        previous = 0

    try:
        yield
    finally:
        if previous:
            try:
                k32.SetPriorityClass(handle, previous)
                logger.info("Process priority restored to 0x%X.", previous)
            except Exception:
                logger.exception("Could not restore process priority.")
