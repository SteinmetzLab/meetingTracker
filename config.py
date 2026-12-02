import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path


class ConfigError(Exception):
    pass


@dataclass
class Config:
    anthropic_api_key: str
    huggingface_token: str
    claude_model: str
    whisper_model_size: str
    whisper_device: str
    whisper_compute_type: str
    audio_sample_rate: int
    audio_chunk_seconds: int
    # Resource caps — see processing/gpu_budget.py. The GPU is also this
    # machine's display adapter, so headroom here is what keeps the desktop
    # responsive while a meeting is being processed.
    gpu_memory_fraction: float
    gpu_headroom_gib: float
    gpu_min_free_gib: float
    gpu_cpu_fallback_when_low: bool
    gpu_yield_ms: int
    whisper_cpu_threads: int
    torch_cpu_threads: int
    whisper_beam_size: int
    diarization_batch_size: int
    # "auto" keeps the VRAM-aware CUDA/CPU planning in gpu_budget.plan_device();
    # "cpu", "mps" or "cuda" forces a device (used on the Mac, which has no CUDA).
    diarization_device: str
    transcribe_window_seconds: int
    low_priority_processing: bool
    trainees_dir: Path
    # Durable lab-knowledge extraction (ai/lab_knowledge.py). The model falls back
    # to claude_model when left blank.
    lab_knowledge_dir: Path
    lab_knowledge_model: str
    # One-off (non-trainee) meetings: one folder per meeting under this directory.
    oneoff_dir: Path
    audio_temp_dir: Path
    supervisor_email: str
    smtp_host: str
    smtp_port: int
    smtp_username: str
    smtp_password: str


def load_config(config_path: Path = None) -> Config:
    if config_path is None:
        # Look relative to this file's directory
        config_path = Path(__file__).parent / "config.json"

    if not config_path.exists():
        raise ConfigError(
            f"config.json not found at {config_path}.\n"
            "Please create it from the template and add your Anthropic API key."
        )

    try:
        with open(config_path, "r", encoding="utf-8") as f:
            data = json.load(f)
    except json.JSONDecodeError as e:
        raise ConfigError(f"config.json is not valid JSON: {e}")

    # Per-platform overrides. The repo lives in Dropbox and is shared between the
    # Windows desktop (CUDA) and a Mac laptop (no CUDA), so machine-specific values
    # (Whisper device, temp dir, thread counts) cannot live in config.json itself.
    # config.darwin.json / config.win32.json, if present, is merged over it key by key.
    overlay_path = config_path.with_name(f"{config_path.stem}.{sys.platform}.json")
    if overlay_path.exists():
        try:
            with open(overlay_path, "r", encoding="utf-8") as f:
                overlay = json.load(f)
        except json.JSONDecodeError as e:
            raise ConfigError(f"{overlay_path.name} is not valid JSON: {e}")
        data.update({k: v for k, v in overlay.items() if not k.startswith("_")})

    # API key: config file first, then environment variable
    api_key = data.get("anthropic_api_key", "")
    if not api_key or api_key == "YOUR_API_KEY_HERE":
        api_key = os.environ.get("ANTHROPIC_API_KEY", "")
    if not api_key:
        raise ConfigError(
            "Anthropic API key not found.\n"
            "Set 'anthropic_api_key' in config.json or set the ANTHROPIC_API_KEY environment variable."
        )

    trainees_dir = data.get("trainees_dir", "trainees")
    # Resolve relative to config file's directory
    trainees_path = (config_path.parent / trainees_dir).resolve()

    # Shared across trainees (unlike summaries), so it sits beside config.json.
    lab_knowledge_dir = (
        config_path.parent / data.get("lab_knowledge_dir", "lab_knowledge")
    ).resolve()

    oneoff_dir = (
        config_path.parent / data.get("oneoff_dir", "oneoff_meetings")
    ).resolve()

    raw_temp = data.get("audio_temp_dir", "")
    if raw_temp:
        audio_temp_path = Path(raw_temp).expanduser().resolve()
    else:
        audio_temp_path = Path.home() / "AppData" / "Local" / "Temp" / "meetingTracker"

    return Config(
        anthropic_api_key=api_key,
        huggingface_token=data.get("huggingface_token", ""),
        claude_model=data.get("claude_model", "claude-sonnet-4-6"),
        whisper_model_size=data.get("whisper_model_size", "base"),
        whisper_device=data.get("whisper_device", "cpu"),
        whisper_compute_type=data.get("whisper_compute_type", "int8"),
        audio_sample_rate=int(data.get("audio_sample_rate", 16000)),
        audio_chunk_seconds=int(data.get("audio_chunk_seconds", 20)),
        gpu_memory_fraction=float(data.get("gpu_memory_fraction", 0.30)),
        gpu_headroom_gib=float(data.get("gpu_headroom_gib", 1.5)),
        gpu_min_free_gib=float(data.get("gpu_min_free_gib", 3.0)),
        gpu_cpu_fallback_when_low=bool(data.get("gpu_cpu_fallback_when_low", True)),
        gpu_yield_ms=int(data.get("gpu_yield_ms", 40)),
        whisper_cpu_threads=int(data.get("whisper_cpu_threads", 4)),
        torch_cpu_threads=int(data.get("torch_cpu_threads", 4)),
        whisper_beam_size=int(data.get("whisper_beam_size", 5)),
        diarization_batch_size=int(data.get("diarization_batch_size", 8)),
        diarization_device=str(data.get("diarization_device", "auto")).lower(),
        transcribe_window_seconds=int(data.get("transcribe_window_seconds", 300)),
        low_priority_processing=bool(data.get("low_priority_processing", True)),
        trainees_dir=trainees_path,
        lab_knowledge_dir=lab_knowledge_dir,
        lab_knowledge_model=data.get("lab_knowledge_model", ""),
        oneoff_dir=oneoff_dir,
        audio_temp_dir=audio_temp_path,
        supervisor_email=data.get("supervisor_email", ""),
        smtp_host=data.get("smtp_host", ""),
        smtp_port=int(data.get("smtp_port", 587)),
        smtp_username=data.get("smtp_username", ""),
        smtp_password=data.get("smtp_password", ""),
    )
