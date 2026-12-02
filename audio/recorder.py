import logging
import threading
import time
from typing import Callable, Optional

import numpy as np

logger = logging.getLogger(__name__)


class MicrophoneError(Exception):
    pass


class AudioRecorder:
    """
    Records audio from the default microphone in a background thread.

    Audio is delivered to the caller in chunks every `chunk_seconds` seconds
    via the `on_chunk` callback. The callback is invoked from a dispatcher
    thread (not the audio thread and not the main thread).

    Usage:
        recorder = AudioRecorder(config)
        recorder.start(on_chunk=my_callback)
        ...
        full_audio = recorder.stop()
    """

    def __init__(self, config):
        self.sample_rate: int = config.audio_sample_rate
        self.chunk_seconds: int = config.audio_chunk_seconds
        self._buffer: list[np.ndarray] = []
        self._full_audio: list[np.ndarray] = []
        self._lock = threading.Lock()
        self._stream = None
        self._recording = False
        self._stop_event = threading.Event()
        self._dispatcher_thread: Optional[threading.Thread] = None
        self._on_chunk: Optional[Callable[[np.ndarray], None]] = None

    def start(
        self,
        on_chunk: Optional[Callable[[np.ndarray], None]] = None,
        device: Optional[int] = None,
    ) -> None:
        """
        Begin recording. If `on_chunk` is given it is called with a float32 mono
        numpy array every `chunk_seconds` seconds from a background thread.

        `on_chunk` is optional: the meeting screen no longer transcribes live, and
        passes nothing. The chunk dispatcher still runs regardless — it is what
        moves audio from the capture buffer into the full recording.

        device: sounddevice device index, or None for system default.
        Raises MicrophoneError if no input device is available.
        """
        try:
            import sounddevice as sd
        except ImportError:
            raise MicrophoneError(
                "sounddevice is not installed. Run: pip install sounddevice"
            )

        # Verify an input device exists
        try:
            sd.query_devices(kind="input")
        except Exception as e:
            raise MicrophoneError(f"No microphone found: {e}")

        self._on_chunk = on_chunk
        self._recording = True
        self._stop_event.clear()
        self._buffer = []
        self._full_audio = []

        try:
            self._stream = sd.InputStream(
                device=device,
                samplerate=self.sample_rate,
                channels=1,
                dtype="float32",
                callback=self._audio_callback,
            )
            self._stream.start()
        except Exception as e:
            self._recording = False
            raise MicrophoneError(f"Failed to open microphone: {e}")

        self._dispatcher_thread = threading.Thread(
            target=self._chunk_dispatcher, daemon=True, name="AudioChunkDispatcher"
        )
        self._dispatcher_thread.start()
        logger.info("AudioRecorder started (sample_rate=%d, chunk=%ds)", self.sample_rate, self.chunk_seconds)

    def _audio_callback(self, indata: np.ndarray, frames: int, time_info, status) -> None:
        """
        Called by sounddevice on the audio thread. Must return quickly.
        Appends a copy of indata to the buffer.
        """
        if status:
            logger.warning("Audio callback status: %s", status)
        with self._lock:
            self._buffer.append(indata.copy().flatten())

    def _chunk_dispatcher(self) -> None:
        """
        Daemon thread: wakes every chunk_seconds, drains the buffer,
        and calls on_chunk with the accumulated audio.
        """
        while not self._stop_event.wait(timeout=self.chunk_seconds):
            self._dispatch_chunk()
        # Final drain after stop
        self._dispatch_chunk()

    def _dispatch_chunk(self) -> None:
        with self._lock:
            if not self._buffer:
                return
            chunk = np.concatenate(self._buffer)
            self._full_audio.append(chunk)
            self._buffer = []

        if len(chunk) < self.sample_rate * 1:  # skip chunks under 1 second
            return

        if self._on_chunk:
            try:
                self._on_chunk(chunk)
            except Exception:
                logger.exception("Error in on_chunk callback")

    def stop(self) -> np.ndarray:
        """
        Stop recording. Returns the full audio as a float32 numpy array.
        Waits for the dispatcher thread to finish its final drain.
        """
        self._recording = False
        self._stop_event.set()

        if self._stream is not None:
            try:
                self._stream.stop()
                self._stream.close()
            except Exception:
                logger.exception("Error stopping audio stream")
            self._stream = None

        if self._dispatcher_thread is not None:
            self._dispatcher_thread.join(timeout=5.0)
            self._dispatcher_thread = None

        if self._full_audio:
            return np.concatenate(self._full_audio)
        return np.array([], dtype=np.float32)

    @staticmethod
    def get_available_devices() -> list[dict]:
        """Return a list of input-capable audio devices."""
        try:
            import sounddevice as sd
            devices = sd.query_devices()
            return [d for d in devices if d.get("max_input_channels", 0) > 0]
        except Exception:
            return []
