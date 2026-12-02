import logging
from typing import Callable, Optional

import numpy as np

from processing import gpu_budget

logger = logging.getLogger(__name__)


class WhisperLoadError(Exception):
    pass


class Transcriber:
    """
    Wraps faster-whisper for local, offline transcription.

    The model is loaded once via load_model() (typically at app startup
    in a background thread). transcribe_chunk() is then called for each
    audio segment; it is BLOCKING and should never be called on the main thread.

    GPU discipline (see processing/gpu_budget.py): every transcribe holds the
    shared GPU_LOCK so it can never run alongside pyannote, and the model's VRAM
    can be handed back between phases via release_gpu() / ensure_gpu(). On this
    machine the GPU is also the display adapter, so an unbounded Whisper is what
    freezes the desktop.
    """

    def __init__(self, config):
        self.config = config
        self.model_size: str = config.whisper_model_size
        self.device: str = config.whisper_device
        self.compute_type: str = config.whisper_compute_type
        self.sample_rate: int = config.audio_sample_rate
        self._model = None
        self.is_loaded: bool = False
        self.load_error: Optional[str] = None

    def load_model(self, on_progress: Optional[Callable[[str], None]] = None) -> None:
        """
        Download (first run) and load the Whisper model into memory.
        Raises WhisperLoadError on failure.

        on_progress: optional callback(message: str) for status updates.
        """
        try:
            from faster_whisper import WhisperModel
        except ImportError:
            raise WhisperLoadError(
                "faster-whisper is not installed. Run: pip install faster-whisper"
            )

        if on_progress:
            on_progress(f"Loading Whisper '{self.model_size}' model...")

        gpu_budget.apply_cpu_limits(self.config)

        cpu_threads = max(1, int(self.config.whisper_cpu_threads))
        logger.info(
            "Loading faster-whisper model: size=%s device=%s compute=%s cpu_threads=%d",
            self.model_size, self.device, self.compute_type, cpu_threads,
        )

        try:
            self._model = WhisperModel(
                self.model_size,
                device=self.device,
                compute_type=self.compute_type,
                # Leave cores for the desktop; ctranslate2 otherwise grabs all
                # 16 logical CPUs for mel-spectrogram work on an 8-core 2.1 GHz part.
                cpu_threads=cpu_threads,
                num_workers=1,
            )
            self.is_loaded = True
            self.load_error = None
            gpu_budget.log_vram("whisper loaded")
            logger.info("Whisper model loaded successfully.")
            if on_progress:
                on_progress(f"Whisper '{self.model_size}' ready.")
        except Exception as e:
            self.load_error = str(e)
            raise WhisperLoadError(f"Failed to load Whisper model: {e}") from e

    def release_gpu(self) -> None:
        """
        Park the model's weights in system RAM, returning its VRAM to the driver.

        NOT called by the pipeline — Whisper is deliberately kept resident because
        loading it takes ~a minute and the app is long-lived. This is a tested
        escape hatch: if VRAM pressure ever returns (a much longer meeting, more
        desktop apps), calling this before diarization and letting the next
        transcribe_chunk() reload frees ~1.5 GiB. Measured 1874 -> 414 MiB.
        """
        inner = getattr(self._model, "model", None)
        if inner is None or self.device != "cuda":
            return
        try:
            if inner.model_is_loaded:
                inner.unload_model(to_cpu=True)
                gpu_budget.release_torch_cache()
                gpu_budget.log_vram("whisper released")
        except Exception:
            logger.exception("Could not release Whisper GPU memory (continuing).")

    def ensure_gpu(self) -> None:
        """Reload weights onto the GPU after a release_gpu()."""
        inner = getattr(self._model, "model", None)
        if inner is None or self.device != "cuda":
            return
        try:
            if not inner.model_is_loaded:
                inner.load_model()
                gpu_budget.log_vram("whisper reloaded")
        except Exception:
            logger.exception("Could not reload Whisper onto GPU (continuing).")

    def transcribe_chunk(self, audio: np.ndarray) -> str:
        """
        Transcribe a float32 mono audio array sampled at self.sample_rate.
        Returns the transcribed text, or an empty string on failure.

        This is a BLOCKING call (2–8 seconds on CPU for a 20s chunk).
        Never call from the main/GUI thread.
        """
        if self._model is None:
            logger.warning("transcribe_chunk called before model was loaded.")
            return ""

        try:
            with gpu_budget.GPU_LOCK:
                self.ensure_gpu()
                segments, _info = self._model.transcribe(
                    audio,
                    beam_size=max(1, int(self.config.whisper_beam_size)),
                    language="en",
                    vad_filter=True,          # skip silent sections
                    vad_parameters={"min_silence_duration_ms": 500},
                )
                text = " ".join(seg.text.strip() for seg in segments)
            return text.strip()
        except Exception:
            logger.exception("Error during transcription chunk")
            return ""

    def transcribe_long(
        self,
        audio: np.ndarray,
        on_progress: Optional[Callable[[str], None]] = None,
    ) -> str:
        """
        Transcribe arbitrarily long audio in bounded windows.

        The full-audio fallback path used to hand a whole meeting to one
        transcribe() call — a 90-minute recording is a 345 MB float32 array whose
        mel spectrogram and decoder state spike memory hard. Windowing keeps peak
        usage flat regardless of meeting length, and yields the GPU between
        windows so the desktop stays responsive.
        """
        window = max(30, int(self.config.transcribe_window_seconds)) * self.sample_rate
        if len(audio) <= window:
            return self.transcribe_chunk(audio)

        n_windows = (len(audio) + window - 1) // window
        logger.info(
            "Transcribing %.1f min of audio in %d windows of %d s.",
            len(audio) / self.sample_rate / 60, n_windows,
            self.config.transcribe_window_seconds,
        )

        parts: list[str] = []
        for i in range(n_windows):
            if on_progress:
                on_progress(f"Transcribing audio ({i + 1}/{n_windows})...", i + 1, n_windows)
            piece = audio[i * window:(i + 1) * window]
            text = self.transcribe_chunk(piece)
            if text.strip():
                parts.append(text.strip())
            gpu_budget.yield_gpu(self.config)

        return " ".join(parts).strip()
