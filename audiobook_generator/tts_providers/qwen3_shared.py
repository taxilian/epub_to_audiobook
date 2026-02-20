import json
import time
from pathlib import Path
from typing import Optional, Any, cast


REPLICATE_MODEL = "qwen/qwen3-tts"
ALIBABA_BASE_URL = "https://dashscope-intl.aliyuncs.com/api/v1"
DEFAULT_ALIBABA_MODEL = "qwen3-tts-flash"

DEFAULT_MLX_BASE_MODEL_06 = "mlx-community/Qwen3-TTS-12Hz-0.6B-Base-bf16"
DEFAULT_MLX_BASE_MODEL = "mlx-community/Qwen3-TTS-12Hz-1.7B-Base-bf16"
DEFAULT_MLX_CUSTOMVOICE_MODEL_06 = "mlx-community/Qwen3-TTS-12Hz-0.6B-CustomVoice-bf16"
DEFAULT_MLX_CUSTOMVOICE_MODEL = "mlx-community/Qwen3-TTS-12Hz-1.7B-CustomVoice-bf16"
DEFAULT_MLX_VOICEDESIGN_MODEL = "mlx-community/Qwen3-TTS-12Hz-1.7B-VoiceDesign-bf16"

SUPPORTED_VOICE_EXTENSIONS = (".wav", ".mp3", ".m4a", ".flac")

DEFAULT_REF_TEXT = (
    "The quick brown fox jumps over the lazy dog. "
    "Voice characterization requires diverse phonemes, varied pacing, and natural intonation patterns. "
    "Hello - this is a sample of the voice I will use for narration."
)


def get_voice_cache_dir() -> Path:
    cache_dir = Path.home() / ".cache" / "epub_to_audiobook" / "voices"
    cache_dir.mkdir(parents=True, exist_ok=True)
    return cache_dir


def resolve_output_dir(output_dir: Optional[Path]) -> Path:
    if output_dir is None:
        return get_voice_cache_dir()
    resolved = Path(output_dir)
    resolved.mkdir(parents=True, exist_ok=True)
    return resolved


def get_voice_path(voice_name: str, output_dir: Optional[Path], fmt: str = "m4a") -> Path:
    return resolve_output_dir(output_dir) / f"{voice_name}.{fmt}"


def get_voice_metadata_path(voice_path: Path) -> Path:
    return voice_path.parent / f"{voice_path.name}.json"


def get_voice_metadata_paths(voice_path: Path):
    return [
        get_voice_metadata_path(voice_path),
        voice_path.with_suffix(".json"),
    ]


def save_voice_metadata(voice_path: Path, prompt: str, ref_text: str, provider: str) -> None:
    metadata = {
        "prompt": prompt,
        "ref_text": ref_text,
        "provider": provider,
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    with open(get_voice_metadata_path(voice_path), "w") as file_obj:
        json.dump(metadata, file_obj, indent=2)


def load_voice_ref_text(ref_audio_path: str, default_ref_text: str = DEFAULT_REF_TEXT) -> str:
    ref_path = Path(ref_audio_path)
    for metadata_path in get_voice_metadata_paths(ref_path):
        if metadata_path.exists():
            try:
                with open(metadata_path, "r") as file_obj:
                    metadata = json.load(file_obj)
                ref_text = metadata.get("ref_text")
                if ref_text:
                    return ref_text
            except Exception:
                pass
    return default_ref_text


def find_voice_file(voice_name: str, output_dir: Optional[Path] = None) -> Optional[Path]:
    resolved_output_dir = resolve_output_dir(output_dir)
    for extension in SUPPORTED_VOICE_EXTENSIONS:
        candidate = resolved_output_dir / f"{voice_name}{extension}"
        if candidate.exists() and candidate.is_file():
            return candidate
    return None


def resolve_voice_reference(ref_audio_value: str) -> Optional[Path]:
    direct_path = Path(ref_audio_value).expanduser()
    if direct_path.exists() and direct_path.is_file():
        return direct_path

    search_dirs = [
        get_voice_cache_dir(),
        Path("./voices"),
    ]
    for search_dir in search_dirs:
        if not search_dir.exists():
            continue
        for extension in SUPPORTED_VOICE_EXTENSIONS:
            candidate = search_dir / f"{ref_audio_value}{extension}"
            if candidate.exists() and candidate.is_file():
                return candidate
    return None


def read_replicate_output(output: Any) -> bytes:
    if output is None:
        raise RuntimeError("Replicate returned empty output")
    if isinstance(output, (bytes, bytearray)):
        return bytes(output)
    if hasattr(output, "read"):
        return cast(bytes, cast(Any, output).read())
    raise RuntimeError("Replicate output is not readable")
