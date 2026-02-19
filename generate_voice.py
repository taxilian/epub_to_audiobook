#!/usr/bin/env python3
"""
Voice Generator Tool for EPUB to Audiobook

Generates a voice sample from a text description using various TTS providers.
Supports MLX (local), Replicate (cloud), and Alibaba Cloud (hosted).
Saves the voice to a named file for later use in audiobook generation.

Usage:
    # Using MLX (local, Apple Silicon only)
    python generate_voice.py "A deep male voice with British accent" my_narrator
    
    # Using Replicate (cloud)
    python generate_voice.py "A deep male voice with British accent" my_narrator --provider replicate
    
    # Using Alibaba Cloud (hosted)
    python generate_voice.py "A deep male voice with British accent" my_narrator --provider alibaba
    
    # List all generated voices
    python generate_voice.py --list
    
    # Delete a voice
    python generate_voice.py --delete my_narrator
"""

import argparse
import base64
import logging
import os
import sys
import time
from pathlib import Path
from typing import Optional

import numpy as np

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

DEFAULT_VOICEDESIGN_MODEL = "mlx-community/Qwen3-TTS-12Hz-1.7B-VoiceDesign-bf16"
REPLICATE_MODEL = "qwen/qwen3-tts"
ALIBABA_BASE_URL = "https://dashscope-intl.aliyuncs.com/api/v1"
DEFAULT_ALIBABA_MODEL = "qwen3-tts-flash"

OLD_SAMPLE_TEXT = (
    "The quick brown fox jumps over the lazy dog. "
    "Voice characterization requires diverse phonemes, varied pacing, and natural intonation patterns. "
    "Hello — this is a sample of the voice I will use for narration. "
    "Today we'll explore topics like frequency, impedance, and signal propagation. "
    "The measured value was 3.1416, and the tolerance was plus or minus 0.000015. "
    "Can you hear the difference between a statement and a question? "
    "This sentence is longer and more conversational, allowing the voice to demonstrate phrasing, breath control, and emphasis across multiple clauses. "
    "I was not looking for love. I was looking for coffee. Preferably large, preferably now. "
    "That's when he walked in — late, windswept, and entirely too confident for a man wearing mismatched socks. "
    "Is this seat taken? he asked, smiling like he already knew the answer. "
    "I glanced at the empty chair. Technically? No. Emotionally? It's complicated. "
    "He laughed — actually laughed — and that was my first mistake. "
    "I told myself I wasn't interested. I told my best friend I was absolutely not interested. "
    "Unfortunately, my heart did not receive the memo. "
    "And when he reached across the table and brushed his fingers against mine, the world did that inconvenient slow-motion thing it only ever does at the worst possible time."
)

SAMPLE_TEXT = (
    "The quick brown fox jumps over the lazy dog. "
    "Clear speech depends on rhythm, emphasis, and timing. "
    "Have you ever noticed how a quiet whisper feels different from a bold declaration? "
    "Listen closely—because the smallest detail can change the entire meaning. "
    "I once counted one, two, three, then forty-seven, and finally one thousand before I understood. "
    "“This,” she said softly, “is where the story begins.” "
    "And now… we continue."
)


def get_voice_cache_dir() -> Path:
    """Get the cache directory for voice samples."""
    cache_dir = Path.home() / ".cache" / "epub_to_audiobook" / "voices"
    cache_dir.mkdir(parents=True, exist_ok=True)
    return cache_dir


def get_voice_path(voice_name: str, output_dir: Optional[Path], fmt: str = "m4a") -> Path:
    """Generate the voice file path - uses just the voice name."""
    if output_dir is None:
        output_dir = get_voice_cache_dir()
    else:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
    
    voice_filename = f"{voice_name}.{fmt}"
    return output_dir / voice_filename


def get_voice_metadata_path(voice_path: Path) -> Path:
    """Get the path to the voice metadata file (e.g., collin.wav.json)."""
    # Use double extension to show it's linked to the audio file
    return voice_path.parent / f"{voice_path.name}.json"


def save_voice_metadata(voice_path: Path, prompt: str, sample_text: str, provider: str) -> None:
    """Save voice generation metadata to a sidecar JSON file."""
    import json

    metadata = {
        "prompt": prompt,
        "ref_text": sample_text,
        "provider": provider,
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S")
    }

    metadata_path = get_voice_metadata_path(voice_path)
    with open(metadata_path, "w") as f:
        json.dump(metadata, f, indent=2)

    logger.debug(f"Saved voice metadata to: {metadata_path}")


def load_voice_ref_text(voice_path: Path) -> Optional[str]:
    """Load the reference text associated with a voice file."""
    import json

    metadata_path = get_voice_metadata_path(voice_path)
    if not metadata_path.exists():
        return None

    try:
        with open(metadata_path, "r") as f:
            metadata = json.load(f)
        return metadata.get("ref_text")
    except Exception:
        return None


def find_voice_file(voice_name: str, output_dir: Optional[Path] = None) -> Optional[Path]:
    """
    Find a voice file by name, checking all supported extensions.
    
    Supported extensions: .wav, .mp3, .m4a
    
    Returns the Path if found, None otherwise.
    """
    if output_dir is None:
        output_dir = get_voice_cache_dir()
    else:
        output_dir = Path(output_dir)
    
    # Check for files with any supported extension
    supported_extensions = [".wav", ".mp3", ".m4a"]
    
    for ext in supported_extensions:
        voice_path = output_dir / f"{voice_name}{ext}"
        if voice_path.exists():
            return voice_path
    
    return None


def generate_voice_mlx(prompt: str, voice_name: str, output_dir: Optional[Path], 
                             force: bool = False, output_format: str = "wav") -> Path:
    """Generate voice using MLX (local, Apple Silicon only)."""
    try:
        from mlx_audio.tts.utils import load_model
        import soundfile as sf
    except ImportError as e:
        logger.error(f"Required dependency missing: {e}")
        logger.error("Please install: pip install mlx-audio soundfile")
        sys.exit(1)
    
    voice_path = get_voice_path(voice_name, output_dir, output_format)
    
    if voice_path.exists() and not force:
        logger.info(f"Voice already exists at: {voice_path}")
        logger.info("Use --force to regenerate")
        return voice_path
    
    logger.info(f"Generating voice using MLX: {voice_name}")
    logger.info(f"Voice description: {prompt}")
    logger.info(f"Output format: {output_format}")
    logger.info(f"Output location: {voice_path}")
    
    try:
        logger.info("Loading VoiceDesign model...")
        voice_design_model = load_model(DEFAULT_VOICEDESIGN_MODEL, fix_mistral_regex=True)
        
        logger.info("Generating voice sample (this may take 30-60 seconds)...")
        results = list(voice_design_model.generate(
            text=SAMPLE_TEXT,
            instruct=prompt,
            language="English",
        ))
        
        if not results:
            raise RuntimeError("VoiceDesign failed to generate audio")
        
        # Concatenate all audio chunks
        import numpy as np
        all_audio = []
        for result in results:
            all_audio.append(np.array(result.audio))
        audio_np = np.concatenate(all_audio)
        
        # Save as WAV first (internal format)
        import tempfile
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp_wav:
            sf.write(tmp_wav.name, audio_np, 24000)
            tmp_wav_path = tmp_wav.name
        
        # Convert to desired format if not WAV
        if output_format != "wav":
            from pydub import AudioSegment
            audio = AudioSegment.from_wav(tmp_wav_path)
            audio.export(str(voice_path), format=output_format)
            logger.info(f"Converted to {output_format.upper()}")
            import os
            os.remove(tmp_wav_path)
        else:
            import shutil
            shutil.move(tmp_wav_path, voice_path)
        
        file_size_kb = voice_path.stat().st_size / 1024
        logger.info(f"✅ Voice generated successfully! ({file_size_kb:.1f} KB)")
        
        save_voice_metadata(voice_path, prompt, SAMPLE_TEXT, "mlx")
        
        return voice_path
        
    except Exception as e:
        logger.error(f"Error generating voice: {e}")
        raise


def generate_voice_replicate(prompt: str, voice_name: str, output_dir: Optional[Path], 
                             force: bool = False, output_format: str = "m4a") -> Path:
    """Generate voice using Replicate (cloud) - uses voice_design mode."""
    # Set polling interval before importing replicate
    os.environ["REPLICATE_POLL_INTERVAL"] = "2.0"
    
    try:
        import replicate
    except ImportError:
        logger.error("replicate package is required. Install with: pip install replicate")
        sys.exit(1)
    
    # Suppress replicate's verbose logging
    logging.getLogger("replicate").setLevel(logging.WARNING)
    
    api_token = os.environ.get("REPLICATE_API_TOKEN")
    if not api_token:
        logger.error("REPLICATE_API_TOKEN environment variable is not set!")
        logger.error("Get your token at: https://replicate.com/account/api-tokens")
        sys.exit(1)
    
    voice_path = get_voice_path(voice_name, output_dir, output_format)
    
    if voice_path.exists() and not force:
        logger.info(f"Voice already exists at: {voice_path}")
        logger.info("Use --force to regenerate")
        return voice_path
    
    logger.info(f"Generating voice using Replicate: {voice_name}")
    logger.info(f"Voice description: {prompt}")
    logger.info(f"Output format: {output_format}")
    logger.info(f"Output location: {voice_path}")
    
    try:
        logger.info("Calling Replicate API (voice_design mode)...")
        start_time = time.time()
        
        # Use voice_design mode with the description
        output = replicate.run(
            REPLICATE_MODEL,
            input={
                "mode": "voice_design",
                "text": SAMPLE_TEXT,
                "voice_description": prompt,
                "language": "auto",
            }
        )
        
        elapsed_time = time.time() - start_time
        logger.info(f"API call completed in {elapsed_time:.1f} seconds")
        
        if output and hasattr(output, 'read'):
            audio_data = output.read()
            
            # Convert to desired format if not WAV
            if output_format != "wav":
                import tempfile
                from pydub import AudioSegment
                
                # Save as WAV first
                with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp_wav:
                    tmp_wav.write(audio_data)
                    tmp_wav_path = tmp_wav.name
                
                # Convert to desired format
                audio = AudioSegment.from_wav(tmp_wav_path)
                audio.export(str(voice_path), format=output_format)
                logger.info(f"Converted to {output_format.upper()}")
                
                import os
                os.remove(tmp_wav_path)
            else:
                voice_path.write_bytes(audio_data)
            
            file_size_kb = voice_path.stat().st_size / 1024
            logger.info(f"✅ Voice generated successfully! ({file_size_kb:.1f} KB)")
            
            save_voice_metadata(voice_path, prompt, SAMPLE_TEXT, "replicate")
            
            return voice_path
        else:
            raise RuntimeError("Replicate returned empty output")
            
    except Exception as e:
        logger.error(f"Error generating voice: {e}")
        raise


def generate_voice_alibaba(prompt: str, voice_name: str, output_dir: Optional[Path],
                           model: str = DEFAULT_ALIBABA_MODEL, force: bool = False, 
                           output_format: str = "m4a") -> Path:
    """Generate voice using Alibaba Cloud (hosted)."""
    try:
        import requests
    except ImportError:
        logger.error("requests package is required. Install with: pip install requests")
        sys.exit(1)
    
    api_key = os.environ.get("DASHSCOPE_API_KEY")
    if not api_key:
        logger.error("DASHSCOPE_API_KEY environment variable is not set!")
        logger.error("Get your API key from: https://www.alibabacloud.com/help/en/model-studio/getting-started/first-api-call-to-qwen")
        sys.exit(1)
    
    voice_path = get_voice_path(voice_name, output_dir, output_format)
    
    if voice_path.exists() and not force:
        logger.info(f"Voice already exists at: {voice_path}")
        logger.info("Use --force to regenerate")
        return voice_path
    
    logger.info(f"Generating voice using Alibaba Cloud: {voice_name}")
    logger.info(f"Voice description: {prompt}")
    logger.info(f"Model: {model}")
    logger.info(f"Output format: {output_format}")
    logger.info(f"Output location: {voice_path}")
    
    try:
        logger.info("Calling Alibaba Cloud API...")
        start_time = time.time()
        
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json"
        }
        
        payload = {
            "model": model,
            "input": {
                "text": SAMPLE_TEXT,
                "voice_instruct": prompt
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
        
        elapsed_time = time.time() - start_time
        logger.info(f"API call completed in {elapsed_time:.1f} seconds")
        
        if response.status_code != 200:
            logger.error(f"API request failed: {response.status_code}")
            logger.error(f"Response: {response.text}")
            raise RuntimeError(f"API request failed: {response.status_code}")
        
        result = response.json()
        
        if "code" in result and result["code"] != "200":
            logger.error(f"API error: {result.get('message', 'Unknown error')}")
            raise RuntimeError(f"API error: {result.get('message', 'Unknown error')}")
        
        output = result.get("output", {})
        audio_b64 = output.get("audio")
        
        if not audio_b64:
            logger.error(f"No audio data in response")
            raise RuntimeError("No audio data in API response")
        
        audio_data = base64.b64decode(audio_b64)
        
        # Convert to desired format if not WAV
        if output_format != "wav":
            import tempfile
            from pydub import AudioSegment
            
            # Save as WAV first (Alibaba returns WAV)
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp_wav:
                tmp_wav.write(audio_data)
                tmp_wav_path = tmp_wav.name
            
            # Convert to desired format
            audio = AudioSegment.from_wav(tmp_wav_path)
            audio.export(str(voice_path), format=output_format)
            logger.info(f"Converted to {output_format.upper()}")
            
            import os
            os.remove(tmp_wav_path)
        else:
            voice_path.write_bytes(audio_data)
        
        file_size_kb = voice_path.stat().st_size / 1024
        logger.info(f"✅ Voice generated successfully! ({file_size_kb:.1f} KB)")
        
        save_voice_metadata(voice_path, prompt, SAMPLE_TEXT, "alibaba")
        
        return voice_path
        
    except requests.exceptions.Timeout:
        logger.error("API request timed out")
        raise RuntimeError("API request timed out after 5 minutes")
    except Exception as e:
        logger.error(f"Error generating voice: {e}")
        raise


def list_voices(output_dir: Optional[Path] = None):
    """List all generated voices."""
    if output_dir is None:
        output_dir = get_voice_cache_dir()
    else:
        output_dir = Path(output_dir)
    
    if not output_dir.exists():
        logger.info(f"No voices found in: {output_dir}")
        return
    
    # Find all voice files with supported extensions
    supported_extensions = [".wav", ".mp3", ".m4a"]
    voices = []
    for ext in supported_extensions:
        voices.extend(output_dir.glob(f"*{ext}"))
    
    if not voices:
        logger.info(f"No voices found in: {output_dir}")
        return
    
    logger.info(f"\nGenerated voices in: {output_dir}")
    logger.info("=" * 60)
    
    for voice_path in sorted(voices):
        size_kb = voice_path.stat().st_size / 1024
        logger.info(f"  - {voice_path.name} ({size_kb:.1f} KB)")
    
    logger.info("\n" + "=" * 60)
    logger.info(f"Total: {len(voices)} voice samples")


def delete_voice(voice_name: str, output_dir: Optional[Path] = None):
    """Delete a voice by name (checks all supported extensions)."""
    if output_dir is None:
        output_dir = get_voice_cache_dir()
    else:
        output_dir = Path(output_dir)
    
    # Try to find and delete with any supported extension
    voice_path = find_voice_file(voice_name, output_dir)
    
    if not voice_path:
        logger.warning(f"No voice found: {voice_name}")
        return
    
    logger.info(f"Deleting: {voice_path}")
    voice_path.unlink()
    logger.info(f"Deleted: {voice_name}")




def clone_voice(audio_file: Path, voice_name: str, output_dir: Optional[Path], 
                prompt: Optional[str] = None, force: bool = False) -> Path:
    """
    Clone a voice from an existing audio file.
    
    Copies the audio file to the voices directory and creates metadata.
    Prints the expected reference text so the user can verify it matches.
    """
    if not audio_file.exists():
        raise FileNotFoundError(f"Audio file not found: {audio_file}")
    
    # Determine output format from input file
    input_ext = audio_file.suffix.lower()
    if input_ext not in [".wav", ".mp3", ".m4a", ".flac"]:
        raise ValueError(f"Unsupported audio format: {input_ext}. Use: wav, mp3, m4a, flac")
    
    output_format = input_ext[1:]  # Remove the dot
    voice_path = get_voice_path(voice_name, output_dir, output_format)
    
    # Check if source and destination are the same file
    same_file = voice_path.exists() and voice_path.resolve() == audio_file.resolve()
    
    if voice_path.exists() and not same_file and not force:
        logger.info(f"Voice already exists at: {voice_path}")
        logger.info("Use --force to overwrite")
        return voice_path
    
    if same_file:
        logger.info(f"Source and destination are the same file: {voice_path}")
        logger.info("Adding metadata without copying...")
    else:
        # Copy the audio file
        import shutil
        shutil.copy2(audio_file, voice_path)
        logger.info(f"Copied audio file to: {voice_path}")
    
    # Use provided prompt or generic description
    voice_prompt = prompt or f"Cloned voice from {audio_file.name}"
    
    # Save metadata with ref_text
    save_voice_metadata(voice_path, voice_prompt, SAMPLE_TEXT, "cloned")
    
    return voice_path


def main():
    parser = argparse.ArgumentParser(
        description="Generate voice samples for audiobook creation using various TTS providers",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Generate using MLX (local, Apple Silicon only - default)
  # Syntax: generate_voice.py "PROMPT" "VOICE_NAME"
  python generate_voice.py "A deep male voice with British accent" narrator

  # Generate using Replicate (cloud)
  python generate_voice.py "A deep male voice with British accent" narrator --provider replicate

  # Generate using Alibaba Cloud (hosted)
  python generate_voice.py "A deep male voice with British accent" narrator --provider alibaba

  # Clone from existing audio file (e.g., your own recording)
  # Syntax: generate_voice.py --clone /path/to/audio.wav "VOICE_NAME"
  python generate_voice.py --clone ~/recordings/my_voice.m4a my_narrator

  # Generate with custom output directory
  python generate_voice.py "Female voice, warm and friendly" alice --output-dir ./my_voices

  # List all generated voices
  python generate_voice.py --list

  # Delete a voice
  python generate_voice.py --delete narrator

  # Force regenerate an existing voice
  python generate_voice.py "A deep male voice" narrator --force

Environment Variables:
  For MLX (local):      No API key needed (runs locally on Apple Silicon)
  
  For Replicate:        REPLICATE_API_TOKEN required
                        Get token at: https://replicate.com/account/api-tokens
  
  For Alibaba Cloud:    DASHSCOPE_API_KEY required
                        Get key at: https://www.alibabacloud.com/help/en/model-studio/getting-started/first-api-call-to-qwen
        """
    )
    
    parser.add_argument(
        "prompt_or_voice",
        help="Voice description/prompt for generation, or voice name for cloning"
    )
    parser.add_argument(
        "voice_name",
        nargs="?",
        help="Name to save the voice as (e.g., 'narrator', 'alice'). Required unless using --clone."
    )
    parser.add_argument(
        "--provider", "-p",
        type=str,
        default="mlx",
        choices=["mlx", "replicate", "alibaba"],
        help="TTS provider to use (default: mlx)"
    )
    parser.add_argument(
        "--output-dir", "-o",
        type=Path,
        default=None,
        help="Directory to save voice samples (default: ~/.cache/epub_to_audiobook/voices/)"
    )
    parser.add_argument(
        "--model", "-m",
        type=str,
        default=None,
        help="Model to use (Alibaba Cloud only: 'qwen3-tts-flash' or 'qwen3-tts-instruct-flash')"
    )
    parser.add_argument(
        "--force", "-f",
        action="store_true",
        help="Overwrite existing voice if it exists"
    )
    parser.add_argument(
        "--list", "-l",
        action="store_true",
        help="List all generated voices"
    )
    parser.add_argument(
        "--delete", "-d",
        metavar="VOICE_NAME",
        help="Delete a voice by name"
    )
    parser.add_argument(
        "--no-prompt",
        action="store_true",
        help="Skip confirmation prompts (for --clone mode)"
    )
    parser.add_argument(
        "--format",
        type=str,
        default="m4a",
        choices=["wav", "mp3", "m4a", "flac"],
        help="Output format for the voice file (default: m4a for smaller file size)"
    )
    parser.add_argument(
        "--clone", "-c",
        type=Path,
        metavar="AUDIO_FILE",
        help="Clone from existing audio file. Usage: generate_voice.py --clone /path/to/audio.m4a voice_name"
    )
    
    args = parser.parse_args()
    
    # Handle list command
    if args.list:
        list_voices(args.output_dir)
        return
    
    # Handle delete command
    if args.delete:
        delete_voice(args.delete, args.output_dir)
        return
    
    # Handle clone command
    if args.clone:
        # Handle positional argument order: when using --clone, user provides:
        #   generate_voice.py --clone /path/to/audio.wav [optional_prompt] voice_name
        # argparse assigns first positional to 'prompt', second to 'voice_name'
        # So if we have voice_name, that's correct. If we only have prompt, that's actually the voice_name
        if args.voice_name:
            # Both provided: prompt is prompt, voice_name is voice_name
            pass
        elif args.prompt_or_voice:
            # Only one positional provided - it's the voice_name, prompt is None
            args.voice_name = args.prompt_or_voice
            args.prompt_or_voice = None
        else:
            parser.error("VOICE_NAME is required when using --clone")
        
        print("\n" + "=" * 60)
        print("VOICE CLONING MODE")
        print("=" * 60)
        print(f"\nSource audio: {args.clone}")
        print(f"Voice name: {args.voice_name}")
        print(f"\nThe reference text that should have been spoken:")
        print("-" * 60)
        print(SAMPLE_TEXT)
        print("-" * 60)
        print("\n⚠️  IMPORTANT: Your audio should contain the text above!")
        print("If your audio contains different text, voice cloning may not work correctly.")
        print()
        
        if not args.no_prompt:
            response = input("Continue? (yes/no): ")
            if response.lower() not in ["yes", "y"]:
                print("Aborted.")
                return
        
        try:
            voice_path = clone_voice(args.clone, args.voice_name, args.output_dir, 
                                     args.prompt_or_voice, args.force)
            
            print("\n" + "=" * 60)
            print("VOICE CLONED SUCCESSFULLY")
            print("=" * 60)
            print(f"\nVoice file: {voice_path}")
            print(f"\nTo use this voice in voice_config.json:")
            print(f'  "ref_audio": "{voice_path}"')
            print()
            
        except Exception as e:
            logger.error(f"Failed to clone voice: {e}")
            sys.exit(1)
        return
    
    # Validate required arguments for generate
    if not args.prompt_or_voice or not args.voice_name:
        parser.error("Both PROMPT and VOICE_NAME are required (unless using --list, --delete, or --clone)")
    
    # Generate voice based on provider
    try:
        if args.provider == "mlx":
            voice_path = generate_voice_mlx(args.prompt_or_voice, args.voice_name, args.output_dir, args.force, args.format)
        elif args.provider == "replicate":
            voice_path = generate_voice_replicate(args.prompt_or_voice, args.voice_name, args.output_dir, args.force, args.format)
        elif args.provider == "alibaba":
            model = args.model or DEFAULT_ALIBABA_MODEL
            voice_path = generate_voice_alibaba(args.prompt_or_voice, args.voice_name, args.output_dir, model, args.force, args.format)
        else:
            parser.error(f"Unknown provider: {args.provider}")
        
        # Print success output
        print("\n" + "=" * 60)
        print("VOICE GENERATED SUCCESSFULLY")
        print("=" * 60)
        print(f"\nProvider: {args.provider}")
        print(f"Voice file: {voice_path}")
        print(f"Voice name: {args.voice_name}")
        print(f"\nTo play the voice sample:")
        print(f"  afplay {voice_path}")
        print(f"\nTo use this voice in voice_config.json:")
        print(f'  "ref_audio": "{voice_path}"')
        print("\n" + "=" * 60)
        print("FULL VOICE CONFIG EXAMPLE")
        print("=" * 60)
        print(f"""
{{
  "default": {{
    "model_name": "mlx-community/Qwen3-TTS-12Hz-1.7B-Base-bf16",
    "ref_audio": "{voice_path}"
  }},
  "rules": []
}}
""")
        
    except Exception as e:
        logger.error(f"Failed to generate voice: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
