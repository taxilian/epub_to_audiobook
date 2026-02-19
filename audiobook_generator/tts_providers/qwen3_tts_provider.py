import hashlib
import io
import logging
import math
import os
import re
import time
from abc import ABC, abstractmethod
from pathlib import Path
from typing import List, Optional, Any

import numpy as np
from pydub import AudioSegment

from audiobook_generator.core.audio_tags import AudioTags
from audiobook_generator.config.general_config import GeneralConfig
from audiobook_generator.utils.utils import split_text, set_audio_tags, resolve_parameter
from audiobook_generator.tts_providers.base_tts_provider import BaseTTSProvider


def load_voice_ref_text(ref_audio_path: str) -> str:
    """Load the reference text from voice metadata file."""
    import json
    from pathlib import Path
    
    metadata_path = Path(ref_audio_path).parent / f"{Path(ref_audio_path).name}.json"
    if metadata_path.exists():
        try:
            with open(metadata_path, "r") as f:
                metadata = json.load(f)
            ref_text = metadata.get("ref_text")
            if ref_text:
                return ref_text
        except Exception:
            pass
    
    # Default fallback text
    return "The quick brown fox jumps over the lazy dog. Voice characterization requires diverse phonemes, varied pacing, and natural intonation patterns. Hello — this is a sample of the voice I will use for narration."



logger = logging.getLogger(__name__)

# Supported backends
BACKEND_MLX = "mlx"
BACKEND_REPLICATE = "replicate"
BACKEND_ALIBABA = "alibaba"

# Replicate model
REPLICATE_MODEL = "qwen/qwen3-tts"

# Alibaba Cloud API
ALIBABA_BASE_URL = "https://dashscope-intl.aliyuncs.com/api/v1"
DEFAULT_ALIBABA_MODEL = "qwen3-tts-flash"

# Default MLX models
DEFAULT_MLX_BASE_MODEL = "mlx-community/Qwen3-TTS-12Hz-0.6B-Base-bf16"
DEFAULT_MLX_VOICEDESIGN_MODEL = "mlx-community/Qwen3-TTS-12Hz-1.7B-VoiceDesign-bf16"

# Language mappings
LANGUAGE_MAPPINGS = {
    "en": "English",
    "zh": "Chinese", 
    "ja": "Japanese",
    "ko": "Korean",
    "es": "Spanish",
    "fr": "French",
    "de": "German",
    "it": "Italian",
    "pt": "Portuguese",
    "ru": "Russian",
    "en-US": "English",
    "en-GB": "English",
    "zh-CN": "Chinese",
    "zh-TW": "Chinese",
    "zh-HK": "Chinese",
    "ja-JP": "Japanese",
    "ko-KR": "Korean",
    "es-ES": "Spanish",
    "es-MX": "Spanish",
    "fr-FR": "French",
    "de-DE": "German",
    "it-IT": "Italian",
    "pt-BR": "Portuguese",
    "pt-PT": "Portuguese",
    "ru-RU": "Russian",
}

# Preset speakers (varies by backend)
QWEN3_VOICES = [
    "Chelsie", "Emily", "Alicia", "Carmen", "Rosalind", "Meredith",
    "Gloria", "Leah", "Andrew", "Raj", "Jack", "Brian", "Rachel",
    "Daniel", "Elena", "Sebastian", "Samuel", "Liam", "Olivia",
]

REPLICATE_SPEAKERS = [
    "Aiden", "Dylan", "Eric", "Ono_anna", "Ryan",
    "Serena", "Sohee", "Uncle_fu", "Vivian"
]


class Qwen3Backend(ABC):
    """Abstract base class for Qwen3-TTS backends."""
    
    @abstractmethod
    def validate_config(self):
        pass
    
    @abstractmethod
    def generate_speech(self, text: str, mode: str, **kwargs) -> bytes:
        """
        Generate speech from text.
        
        Args:
            text: Text to synthesize
            mode: 'custom_voice', 'voice_clone', or 'voice_design'
            **kwargs: Backend-specific parameters
            
        Returns:
            Audio data as bytes
        """
        pass


class MlxBackend(Qwen3Backend):
    """MLX-Audio backend for local Qwen3-TTS inference."""
    
    def __init__(self, model_name: str):
        self.model_name = model_name
        self._models = {}
        
    def validate_config(self):
        try:
            from mlx_audio.tts.utils import load_model
        except ImportError:
            raise ImportError("mlx-audio is required. Install with: pip install mlx-audio")
    
    def _get_model(self, model_name: str):
        if model_name not in self._models:
            from mlx_audio.tts.utils import load_model
            logger.info(f"Loading MLX model: {model_name}")
            self._models[model_name] = load_model(model_name, fix_mistral_regex=True)
        return self._models[model_name]
    
    def generate_speech(self, text: str, mode: str, **kwargs) -> bytes:
        import soundfile as sf
        import io
        
        if mode == "custom_voice":
            model = self._get_model(self.model_name)
            speaker = kwargs.get('speaker', 'Chelsie')
            language = kwargs.get('language', 'English')
            
            results = list(model.generate(
                text=text,
                voice=speaker,
                language=language,
            ))
            
        elif mode == "voice_clone":
            ref_audio = kwargs.get('ref_audio')
            language = kwargs.get('language', 'English')
            model = self._get_model(DEFAULT_MLX_BASE_MODEL)
            
            # Load the specific ref_text used when generating this voice
            ref_text = load_voice_ref_text(ref_audio)
            logger.debug(f"Using ref_text: {ref_text[:60]}...")
            
            results = list(model.generate(
                text=text,
                language=language,
                ref_audio=ref_audio,
                ref_text=ref_text,
            ))
            
        elif mode == "voice_design":
            voice_description = kwargs.get('voice_description', '')
            language = kwargs.get('language', 'English')
            model = self._get_model(DEFAULT_MLX_VOICEDESIGN_MODEL)
            
            results = list(model.generate(
                text=text,
                instruct=voice_description,
                language=language,
            ))
        else:
            raise ValueError(f"Unknown mode: {mode}")
        
        if not results:
            raise RuntimeError("MLX TTS failed to generate audio")
        
        all_audio = []
        for result in results:
            all_audio.append(np.array(result.audio))
        audio_data = np.concatenate(all_audio)
        
        buffer = io.BytesIO()
        sf.write(buffer, audio_data, 24000, format='WAV')
        buffer.seek(0)
        return buffer.read()


class ReplicateBackend(Qwen3Backend):
    """Replicate cloud API backend for Qwen3-TTS."""
    
    def __init__(self):
        self.api_token = os.environ.get("REPLICATE_API_TOKEN")
        os.environ["REPLICATE_POLL_INTERVAL"] = "2.0"
        
    def validate_config(self):
        try:
            import replicate
        except ImportError:
            raise ImportError("replicate is required. Install with: pip install replicate")
        
        if not self.api_token:
            raise ValueError("REPLICATE_API_TOKEN environment variable is required")
        
        logging.getLogger("replicate").setLevel(logging.WARNING)
    
    def generate_speech(self, text: str, mode: str, **kwargs) -> bytes:
        import replicate
        
        input_params = {
            "mode": mode,
            "text": text,
            "language": kwargs.get('language', 'auto'),
        }
        
        if mode == "custom_voice":
            input_params["speaker"] = kwargs.get('speaker', 'Serena')
        elif mode == "voice_clone":
            ref_audio = kwargs.get('ref_audio')
            if ref_audio and os.path.exists(ref_audio):
                input_params["reference_audio"] = open(ref_audio, "rb")
        elif mode == "voice_design":
            input_params["voice_description"] = kwargs.get('voice_description', '')
        
        output = replicate.run(REPLICATE_MODEL, input=input_params)
        
        if output and hasattr(output, 'read'):
            return output.read()
        else:
            raise RuntimeError("Replicate returned empty output")


class AlibabaBackend(Qwen3Backend):
    """Alibaba Cloud Model Studio backend for Qwen3-TTS."""
    
    def __init__(self, model: str = DEFAULT_ALIBABA_MODEL):
        self.api_key = os.environ.get("DASHSCOPE_API_KEY")
        self.model = model
        
    def validate_config(self):
        try:
            import requests
        except ImportError:
            raise ImportError("requests is required. Install with: pip install requests")
        
        if not self.api_key:
            raise ValueError("DASHSCOPE_API_KEY environment variable is required")
    
    def generate_speech(self, text: str, mode: str, **kwargs) -> bytes:
        import requests
        import base64
        
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json"
        }
        
        # Map modes to Alibaba parameters
        if mode == "voice_design":
            voice_instruct = kwargs.get('voice_description', '')
        elif mode == "voice_clone":
            voice_instruct = "Clone voice from reference audio"
        else:
            voice_instruct = kwargs.get('speaker', 'Serena')
        
        payload = {
            "model": self.model,
            "input": {
                "text": text,
                "voice_instruct": voice_instruct
            },
            "parameters": {
                "sample_rate": 24000,
                "format": "wav"
            }
        }
        
        response = requests.post(
            f"{ALIBABA_BASE_URL}/services/aigc/multimodal/generation",
            headers=headers,
            json=payload,
            timeout=300
        )
        
        if response.status_code != 200:
            raise RuntimeError(f"API request failed: {response.status_code}")
        
        result = response.json()
        
        if "code" in result and result["code"] != "200":
            raise RuntimeError(f"API error: {result.get('message', 'Unknown error')}")
        
        audio_b64 = result.get("output", {}).get("audio")
        if not audio_b64:
            raise RuntimeError("No audio data in API response")
        
        return base64.b64decode(audio_b64)


class Qwen3TTSProvider(BaseTTSProvider):
    """
    Unified Qwen3-TTS Provider supporting multiple backends.
    
    Supports:
    - mlx: Local inference using MLX-Audio (Apple Silicon)
    - replicate: Cloud inference via Replicate API
    - alibaba: Cloud inference via Alibaba Cloud Model Studio
    """
    
    def __init__(self, config: GeneralConfig):
        self.backend_name = getattr(config, 'qwen3_backend', 'mlx')
        self.price = 0.003
        
        # Initialize backend BEFORE calling super().__init__ which calls validate_config
        if self.backend_name == BACKEND_MLX:
            model = config.model_name or DEFAULT_MLX_BASE_MODEL
            self.backend = MlxBackend(model)
        elif self.backend_name == BACKEND_REPLICATE:
            self.backend = ReplicateBackend()
        elif self.backend_name == BACKEND_ALIBABA:
            model = getattr(config, 'alibaba_model', DEFAULT_ALIBABA_MODEL)
            self.backend = AlibabaBackend(model)
        else:
            raise ValueError(f"Unknown Qwen3 backend: {self.backend_name}. Use: mlx, replicate, alibaba")
        
        super().__init__(config)
    
    def __str__(self) -> str:
        return f"{super().__str__()}, backend={self.backend_name}"
    
    def _resolve_voice_file(self, ref_audio_value: str) -> Optional[Path]:
        """Resolve a voice name or path to an actual file."""
        path = Path(ref_audio_value).expanduser()
        if path.exists() and path.is_file():
            return path
        
        voice_name = ref_audio_value
        supported_extensions = [".wav", ".mp3", ".m4a"]
        
        search_dirs = [
            Path.home() / ".cache" / "epub_to_audiobook" / "voices",
            Path("./voices"),
        ]
        
        for search_dir in search_dirs:
            if search_dir.exists():
                for ext in supported_extensions:
                    voice_path = search_dir / f"{voice_name}{ext}"
                    if voice_path.exists():
                        return voice_path
        
        return None
    
    def _get_language(self) -> str:
        lang = self.config.language or "en-US"
        return LANGUAGE_MAPPINGS.get(lang, "auto")
    
    def text_to_speech(self, text: str, output_file: str, audio_tags: AudioTags):
        # Resolve voice parameters
        voice_params = resolve_parameter(self.config.voice_name, audio_tags)
        
        if isinstance(voice_params, dict):
            voice_name = voice_params.get('voice_name', 'Serena')
            language = voice_params.get('language', self.config.language)
            voice_description = voice_params.get('voice_description', 
                getattr(self.config, 'qwen3_voice_description', None))
            ref_audio = voice_params.get('ref_audio', None)
        else:
            voice_name = voice_params
            language = self.config.language
            voice_description = getattr(self.config, 'qwen3_voice_description', None)
            ref_audio = None
        
        language = self._get_language()
        
        # Determine mode
        if voice_description:
            mode = "voice_design"
            kwargs = {'voice_description': voice_description, 'language': language}
            logger.info(f"Using voice_design mode for chapter '{audio_tags.title}'")
        elif ref_audio:
            resolved_path = self._resolve_voice_file(ref_audio)
            if resolved_path:
                mode = "voice_clone"
                kwargs = {'ref_audio': str(resolved_path), 'language': language}
                logger.info(f"Using voice_clone mode for chapter '{audio_tags.title}' with {resolved_path}")
            else:
                logger.warning(f"Could not find voice file for '{ref_audio}', falling back to voice_design")
                mode = "voice_design"
                kwargs = {'voice_description': f"Voice named {ref_audio}", 'language': language}
        elif voice_name in (QWEN3_VOICES + REPLICATE_SPEAKERS):
            mode = "custom_voice"
            kwargs = {'speaker': voice_name, 'language': language}
            logger.info(f"Using custom_voice mode with speaker '{voice_name}' for chapter '{audio_tags.title}'")
        else:
            mode = "voice_design"
            kwargs = {'voice_description': "A clear and natural speaking voice", 'language': language}
            logger.info(f"Using default voice_design mode for chapter '{audio_tags.title}'")
        
        # Split into paragraphs at @BRK# markers
        break_string = self.get_break_string()
        if break_string in text:
            paragraphs = text.split(break_string)
            paragraphs = [re.sub(r'\s+', ' ', p).strip() for p in paragraphs if p.strip()]
        else:
            paragraphs = [text]
        
        # Build text chunks - combine paragraphs up to max chunk size
        max_chars = 4000 if self.config.language and self.config.language.startswith("zh") else 6000
        
        text_chunks = []
        current_chunk = ""
        PARAGRAPH_BREAK = "\n\n"
        
        for paragraph in paragraphs:
            # If adding this paragraph would exceed max_chars, start a new chunk
            test_chunk = current_chunk + PARAGRAPH_BREAK + paragraph if current_chunk else paragraph
            if len(test_chunk) <= max_chars:
                current_chunk = test_chunk
            else:
                # Save current chunk and start new one
                if current_chunk:
                    text_chunks.append(current_chunk)
                current_chunk = paragraph
                
                # If single paragraph is too long, split it
                if len(paragraph) > max_chars:
                    chunks = split_text(paragraph, max_chars, self.config.language or "en-US")
                    text_chunks.extend(chunks[:-1])
                    current_chunk = chunks[-1]
        
        # Don't forget the last chunk
        if current_chunk:
            text_chunks.append(current_chunk)
        
        total_chunks = len(text_chunks)
        total_chars = sum(len(c) for c in text_chunks)
        logger.info(f"Chapter '{audio_tags.title}': {total_chars} characters, {total_chunks} chunks")
        
        audio_segments = []
        chunk_ids = []
        start_time = time.time()
        
        for i, chunk in enumerate(text_chunks, 1):
            chunk_id = f"chapter-{audio_tags.idx}_{audio_tags.title}_chunk_{i}_of_{total_chunks}"
            chunk_start_time = time.time()
            progress_pct = (i - 1) / total_chunks * 100
            
            logger.info(f"[CHUNK {i}/{total_chunks}] Text: '{chunk[:80]}{'...' if len(chunk) > 80 else ''}' ({len(chunk)} chars)")
            
            if i > 1:
                elapsed = time.time() - start_time
                avg_time_per_chunk = elapsed / (i - 1)
                remaining_chunks = total_chunks - (i - 1)
                eta_seconds = avg_time_per_chunk * remaining_chunks
                eta_str = f", ETA: {int(eta_seconds // 60)}m {int(eta_seconds % 60)}s"
            else:
                eta_str = ""
            
            logger.info(f"[{progress_pct:.1f}%] Processing chunk {i}/{total_chunks} ({len(chunk)} chars){eta_str}")
            
            try:
                audio_data = self.backend.generate_speech(chunk, mode, **kwargs)
                audio_segments.append(io.BytesIO(audio_data))
                chunk_ids.append(chunk_id)
                
                chunk_time = time.time() - chunk_start_time
                logger.info(f"✅ Chunk {i}/{total_chunks} complete in {chunk_time:.1f}s")
                
            except Exception as e:
                logger.exception(f"Error generating audio for chunk {chunk_id}: {e}")
                raise
        
        total_time = time.time() - start_time
        avg_speed = total_chars / total_time if total_time > 0 else 0
        logger.info(f"Chapter '{audio_tags.title}' complete: {total_chunks} chunks, {total_chars} chars, {total_time:.1f}s ({avg_speed:.0f} chars/sec)")
        
        if audio_segments:
            from audiobook_generator.utils.utils import merge_audio_segments
            use_pydub = self.config.use_pydub_merge if self.config.use_pydub_merge else True
            merge_audio_segments(
                audio_segments, 
                output_file, 
                self.get_output_file_extension(), 
                chunk_ids, 
                use_pydub
            )
            set_audio_tags(output_file, audio_tags)
        else:
            raise RuntimeError("No audio segments were generated")
    
    def get_break_string(self):
        return " @BRK#"
    
    def get_output_file_extension(self):
        supported = ["wav", "mp3", "flac", "ogg", "aac"]
        if self.config.output_format and self.config.output_format.lower() in supported:
            return self.config.output_format.lower()
        return "wav"
    
    def validate_config(self):
        self.backend.validate_config()
        
        supported = ["wav", "mp3", "flac", "ogg", "aac"]
        if self.config.output_format and self.config.output_format.lower() not in supported:
            raise ValueError(f"Unsupported output format: {self.config.output_format}")
    
    def estimate_cost(self, total_chars):
        if self.backend_name in (BACKEND_REPLICATE, BACKEND_ALIBABA):
            return math.ceil(total_chars / 1000) * self.price
        return 0  # MLX is free
