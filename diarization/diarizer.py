import logging
import threading
from typing import Callable, Optional

import numpy as np

from processing import gpu_budget

logger = logging.getLogger(__name__)


class DiarizationLoadError(Exception):
    pass


class Diarizer:
    """
    Wraps pyannote speaker-diarization-3.1 for post-meeting speaker labeling.

    Load is triggered lazily (call load_pipeline() once, typically when
    recording begins). diarize() and build_labeled_transcript() are blocking
    and must be called from a background thread.

    Resource discipline (see processing/gpu_budget.py): the device is chosen from
    VRAM actually free at load time, torch's allocations are hard-capped so an
    over-run raises a catchable OOM instead of triggering WDDM's desktop-freezing
    paging, batch sizes are reduced from pyannote's defaults to flatten the peak,
    and diarize() holds the shared GPU_LOCK.
    """

    def __init__(self, config):
        self.config = config
        self.hf_token: str = config.huggingface_token
        self.sample_rate: int = config.audio_sample_rate
        self._pipeline = None
        self.is_loaded: bool = False
        self.load_error: Optional[str] = None
        self.device_str: str = "cpu"
        self._load_lock = threading.Lock()

    def load_pipeline(self, on_progress: Optional[Callable[[str], None]] = None) -> None:
        """
        Download (first run) and load the diarization pipeline.
        Thread-safe — safe to call multiple times; loads only once.
        Raises DiarizationLoadError on failure.
        """
        with self._load_lock:
            if self.is_loaded:
                return

            try:
                from pyannote.audio import Pipeline
            except ImportError:
                raise DiarizationLoadError(
                    "pyannote.audio is not installed. Run: pip install pyannote.audio"
                )

            if not self.hf_token:
                raise DiarizationLoadError(
                    "No HuggingFace token configured. Set huggingface_token in config.json."
                )

            if on_progress:
                on_progress("Loading speaker diarization model...")

            logger.info("Loading pyannote speaker-diarization-3.1 pipeline...")

            try:
                import torch

                gpu_budget.apply_cpu_limits(self.config)
                gpu_budget.log_vram("before diarizer load")

                # Pick the device from VRAM actually free right now, then cap our
                # share of it. Both matter: the card is shared with the desktop.
                self.device_str = gpu_budget.plan_device(self.config)
                if self.device_str == "cuda":
                    gpu_budget.apply_vram_cap(self.config)
                device = torch.device(self.device_str)
                logger.info("Loading diarization pipeline on %s.", device)

                self._pipeline = Pipeline.from_pretrained(
                    "pyannote/speaker-diarization-3.1",
                    token=self.hf_token,
                )
                self._apply_batch_caps()
                self._pipeline.to(device)
                self.is_loaded = True
                self.load_error = None
                gpu_budget.log_vram("after diarizer load")
                logger.info("Diarization pipeline loaded on %s.", device)
                if on_progress:
                    on_progress(f"Speaker diarization model ready ({device}).")
            except Exception as e:
                self.load_error = str(e)
                raise DiarizationLoadError(f"Failed to load diarization pipeline: {e}") from e

    def _apply_batch_caps(self) -> None:
        """
        Shrink pyannote's inference batches (default 32) to bound the VRAM spike.

        On a 90-minute meeting the segmentation and embedding passes are where
        usage peaks; smaller batches trade a modest amount of speed for a much
        lower ceiling.
        """
        n = max(1, int(self.config.diarization_batch_size))
        for attr in ("segmentation_batch_size", "embedding_batch_size"):
            try:
                if hasattr(self._pipeline, attr):
                    setattr(self._pipeline, attr, n)
            except Exception:
                logger.warning("Could not set pyannote %s.", attr)
        logger.info("Capped pyannote segmentation/embedding batch size at %d.", n)

    def release_cache(self) -> None:
        """
        Hand torch's cached VRAM back to the driver, leaving the model resident.

        An earlier version also moved the pipeline to CPU. That was a bad trade
        and caused a severe regression: nothing moved it back, so every meeting
        after the first in a session diarized on CPU — 48 minutes to 3 hours
        instead of 98 seconds. Measurement says residency was never the problem
        anyway; pyannote's weights are only ~110 MiB, while the caching
        allocator's high-water mark was 746 MiB after a 10-minute diarization.
        Emptying the cache captures nearly all the benefit with none of the risk.
        """
        if self._pipeline is None:
            return
        gpu_budget.release_torch_cache()
        gpu_budget.log_vram("diarizer cache released")

    def ensure_device(self) -> None:
        """
        Put the pipeline on the GPU if VRAM now allows.

        The device is planned once at load time, but that decision can be wrong
        later: VRAM is chosen based on what was free at startup, and a load that
        legitimately fell back to CPU would otherwise stay there for the whole
        life of the app. Re-checking per meeting keeps a single early-morning
        VRAM squeeze from silently costing hours on every later meeting.
        """
        if self._pipeline is None or self.device_str == "cuda":
            return
        if gpu_budget.forced_device(self.config):
            return  # the config pinned a device; never second-guess it
        if gpu_budget.plan_device(self.config) != "cuda":
            return
        try:
            import torch
            gpu_budget.apply_vram_cap(self.config)
            self._pipeline.to(torch.device("cuda"))
            self.device_str = "cuda"
            logger.info("Moved diarization pipeline back onto the GPU.")
        except Exception:
            logger.exception("Could not move diarizer to GPU; staying on CPU.")

    def diarize(self, audio: np.ndarray, num_speakers: Optional[int] = 2) -> list[tuple[float, float, str]]:
        """
        Run speaker diarization on a float32 mono audio array. num_speakers=None
        lets pyannote estimate the count (used when a one-off meeting's size is
        not known).
        Returns [(start_sec, end_sec, speaker_id), ...] sorted by start time.
        speaker_id values are 'SPEAKER_00', 'SPEAKER_01', etc.
        """
        if self._pipeline is None:
            raise DiarizationLoadError("Pipeline not loaded. Call load_pipeline() first.")

        import torch
        self.ensure_device()
        if self.device_str == "cpu" and torch.cuda.is_available():
            logger.warning(
                "Diarizing on CPU — expect 30-100x the GPU runtime (hours, not "
                "minutes) for a long meeting. Free some VRAM to avoid this."
            )
        waveform = torch.tensor(audio).unsqueeze(0)  # (1, samples)

        # The lock keeps any other GPU work from running concurrently.
        with gpu_budget.GPU_LOCK:
            try:
                result = self._pipeline(
                    {"waveform": waveform, "sample_rate": self.sample_rate},
                    num_speakers=num_speakers,
                )
            except Exception:
                # torch's MPS backend still lacks some ops and has had correctness
                # bugs; a failure there should cost minutes on the CPU, not the
                # meeting's speaker labels. For the rest of the session, stay on CPU.
                if self.device_str != "mps":
                    raise
                logger.exception("Diarization failed on MPS; retrying on CPU.")
                self._pipeline.to(torch.device("cpu"))
                self.device_str = "cpu"
                result = self._pipeline(
                    {"waveform": waveform, "sample_rate": self.sample_rate},
                    num_speakers=num_speakers,
                )
        annotation = result.speaker_diarization

        segments = [
            (turn.start, turn.end, speaker)
            for turn, _, speaker in annotation.itertracks(yield_label=True)
        ]
        return sorted(segments, key=lambda x: x[0])

    def speaker_durations(self, segments: list[tuple[float, float, str]]) -> dict[str, float]:
        """Return total speaking time in seconds for each speaker ID."""
        durations: dict[str, float] = {}
        for start, end, spk in segments:
            durations[spk] = durations.get(spk, 0.0) + (end - start)
        return durations

    def build_labeled_transcript(
        self,
        audio: np.ndarray,
        segments: list[tuple[float, float, str]],
        transcriber,
        on_progress: Optional[Callable[[str], None]] = None,
    ) -> str:
        """
        Transcribe each speaker segment and return a labeled transcript string.

        Speakers are labeled generically as "Speaker 1", "Speaker 2", etc.
        (sorted by pyannote speaker ID). The caller or a downstream LLM can
        resolve the actual identities from conversational context.

        Returns empty string if no usable segments were found.
        """
        if not segments:
            return ""

        # Map pyannote IDs → stable "Speaker N" labels (sorted for consistency)
        all_ids = sorted({spk for _, _, spk in segments})
        id_to_label = {spk: f"Speaker {i + 1}" for i, spk in enumerate(all_ids)}

        def label_for(spk: str) -> str:
            return id_to_label[spk]

        # Merge consecutive same-speaker turns
        merged: list[list] = []
        for start, end, spk in segments:
            if merged and merged[-1][2] == spk:
                merged[-1][1] = end
            else:
                merged.append([start, end, spk])

        # Transcribe each merged turn
        lines = []
        for i, (start, end, spk) in enumerate(merged):
            if on_progress:
                # This is the one stage with a real completion fraction, so pass
                # the counts through for the job panel's progress bar.
                on_progress(
                    f"Transcribing speaker segments ({i + 1}/{len(merged)})...",
                    i + 1, len(merged),
                )

            start_sample = int(start * self.sample_rate)
            end_sample = int(end * self.sample_rate)
            segment_audio = audio[start_sample:end_sample]

            if len(segment_audio) < self.sample_rate * 0.5:  # skip <0.5s
                continue

            text = transcriber.transcribe_chunk(segment_audio)
            if text.strip():
                lines.append(f"[{label_for(spk)}]: {text.strip()}")

            # Hundreds of back-to-back kernels with no gap is what starves the
            # display driver. Pausing briefly costs seconds overall.
            gpu_budget.yield_gpu(self.config)

        return "\n".join(lines)
