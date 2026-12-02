import json
import sys

from config import load_config


def _write(tmp, name, data):
    (tmp / name).write_text(json.dumps(data))


def test_platform_overlay_is_merged(tmp_path):
    _write(tmp_path, "config.json", {
        "anthropic_api_key": "k", "whisper_device": "cuda", "whisper_compute_type": "float16",
        "audio_temp_dir": "C:/Users/someone/Temp", "whisper_cpu_threads": 6,
    })
    _write(tmp_path, f"config.{sys.platform}.json", {
        "_comment": "ignored", "whisper_device": "cpu", "whisper_compute_type": "int8",
        "audio_temp_dir": "~/Library/Caches/mt", "diarization_device": "MPS",
    })
    cfg = load_config(tmp_path / "config.json")
    assert cfg.whisper_device == "cpu"
    assert cfg.whisper_compute_type == "int8"
    assert cfg.whisper_cpu_threads == 6            # untouched keys survive
    assert cfg.diarization_device == "mps"         # normalized to lower case
    assert str(cfg.audio_temp_dir).endswith("Library/Caches/mt")
    assert not hasattr(cfg, "_comment")
    assert cfg.oneoff_dir == (tmp_path / "oneoff_meetings").resolve()


def test_no_overlay_keeps_config(tmp_path):
    _write(tmp_path, "config.json", {"anthropic_api_key": "k", "whisper_device": "cuda"})
    cfg = load_config(tmp_path / "config.json")
    assert cfg.whisper_device == "cuda"
    assert cfg.diarization_device == "auto"


def test_other_platform_overlay_is_ignored(tmp_path):
    _write(tmp_path, "config.json", {"anthropic_api_key": "k", "whisper_device": "cuda"})
    other = "win32" if sys.platform != "win32" else "darwin"
    _write(tmp_path, f"config.{other}.json", {"whisper_device": "cpu"})
    assert load_config(tmp_path / "config.json").whisper_device == "cuda"
