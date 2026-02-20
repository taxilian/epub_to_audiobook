#!/usr/bin/env python3
"""
Voice Generator Tool for EPUB to Audiobook

Generates a voice sample from a text description using various TTS providers.
Supports MLX (local), Replicate (cloud), and Alibaba Cloud (hosted).
Saves the voice to a named file for later use in audiobook generation.

Usage:
    # Using MLX (local, Apple Silicon only)
    python generate_voice.py --prompt "A deep male voice with British accent" --name my_narrator
    
    # Using Replicate (cloud)
    python generate_voice.py --prompt "A deep male voice with British accent" --name my_narrator --type replicate
    
    # Using Alibaba Cloud (hosted)
    python generate_voice.py --prompt "A deep male voice with British accent" --name my_narrator --type alibaba
    
    # List all generated voices
    python generate_voice.py --list
    
    # Delete a voice
    python generate_voice.py --delete my_narrator
"""

import argparse
import io
import logging
import sys
from pathlib import Path
from typing import Any, Iterable, List, Optional, Tuple, cast

from pydub import AudioSegment
from audiobook_generator.tts_providers.qwen3_tts_provider import MlxBackend, ReplicateBackend, AlibabaBackend
from audiobook_generator.tts_providers.qwen3_shared import (
    DEFAULT_ALIBABA_MODEL,
    DEFAULT_MLX_VOICEDESIGN_MODEL,
    SUPPORTED_VOICE_EXTENSIONS,
    get_voice_cache_dir,
    get_voice_path,
    save_voice_metadata,
    find_voice_file,
)

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Some day maybe...
SAMPLE_SCRIPT = ( 
#     ("neutral, steady narration",
     "The quick brown fox jumps over the lazy dog."
#     ("clear and instructional",
     "Clear speech depends on rhythm, emphasis, and timing."
#     ("genuinely curious, rising intonation",
      "Have you ever noticed how a quiet whisper feels different from a bold declaration?"
#     ("measured contrast, slight emphasis on subtle and everything",
      "Sometimes the difference is subtle; sometimes it changes everything."
#     ("precise and technical articulation",
      "The measured value was three point one four one six, with a tolerance of plus or minus zero point zero zero zero zero one five."
#     ("firm but controlled emphasis",
      "Precision matters — especially when small differences carry significant consequences."
#     ("natural, flowing and conversational",
      "Now listen carefully: this sentence is longer and more conversational, allowing phrasing, breath control, and emphasis to stretch naturally across multiple clauses without rushing."
#     ("light and playful dialogue tone",
      "Is this seat taken?"
#     ("calm, slightly reflective",
      "I glanced at the empty chair."
#     ("short and matter-of-fact",
      "Technically, no."
#     ("dry, understated humor with rising inflection",
      "Emotionally? It is complicated."
#     ("confident but restrained",
      "He laughed — not loudly, but with quiet confidence — and the mood shifted almost instantly."
#     ("sharp and brief, slightly brighter energy",
      "Wait. Did you hear that shift?"
#     ("demonstrative, slightly instructional",
      "A statement settles downward. A question rises at the end."
#     ("controlled energy, subtle lift",
      "Energy can lift a phrase, soften it, sharpen it, or let it rest."
#     ("warm, confident conclusion without fading",
      "And when timing, tone, and intention align, even an ordinary sentence becomes something memorable."
)

TARGET_SEGMENT_DBFS = -20.0
SEGMENT_SILENCE_MS = 300


def get_sample_ref_text() -> str:
    return " ".join(line for _, line in get_sample_script_items())


def get_sample_script_items() -> List[Tuple[str, str]]:
    raw_script: Any = SAMPLE_SCRIPT

    if isinstance(raw_script, str):
        text = raw_script.strip()
        return [("neutral, steady narration", text)] if text else []

    items: List[Tuple[str, str]] = []
    for entry in cast(Iterable[object], raw_script):
        if isinstance(entry, (tuple, list)):
            if len(entry) >= 2:
                style_instruction = str(entry[0]).strip()
                line = str(entry[1]).strip()
            elif len(entry) == 1:
                style_instruction = "neutral, steady narration"
                line = str(entry[0]).strip()
            else:
                continue
        else:
            style_instruction = "neutral, steady narration"
            line = str(entry).strip()

        if line:
            items.append((style_instruction, line))

    return items


def get_audio_export_kwargs(output_format: str) -> dict:
    if output_format == "m4a":
        return {"format": "mp4", "codec": "aac"}
    return {"format": output_format}


def iter_sample_script_prompts(voice_prompt: str):
    base_prompt = voice_prompt.strip()
    for style_instruction, line in get_sample_script_items():
        if style_instruction:
            styled_prompt = f"{base_prompt} Speaking style: {style_instruction}."
        else:
            styled_prompt = base_prompt
        yield styled_prompt, line


def generate_voice_with_backend(provider_name: str, backend, prompt: str, voice_name: str,
                                output_dir: Optional[Path], force: bool = False,
                                output_format: str = "m4a") -> Path:
    voice_path = get_voice_path(voice_name, output_dir, output_format)
    sample_ref_text = get_sample_ref_text()

    if voice_path.exists() and not force:
        logger.info(f"Voice already exists at: {voice_path}")
        logger.info("Use --force to regenerate")
        return voice_path

    logger.info(f"Generating voice using {provider_name}: {voice_name}")
    logger.info(f"Voice description: {prompt}")
    logger.info(f"Output format: {output_format}")
    logger.info(f"Output location: {voice_path}")

    try:
        backend.validate_config()

        script_items = list(iter_sample_script_prompts(prompt))
        if not script_items:
            raise RuntimeError("SAMPLE_SCRIPT has no usable entries")

        script_audio_segments = []
        for idx, (styled_prompt, line_text) in enumerate(script_items, 1):
            logger.info(f"Generating segment {idx}/{len(script_items)}")
            audio_data = backend.generate_speech(
                line_text,
                "voice_design",
                voice_description=styled_prompt,
                language="English",
            )
            segment = AudioSegment.from_file(io.BytesIO(audio_data), format="wav")
            if segment.dBFS != float("-inf"):
                segment = segment.apply_gain(TARGET_SEGMENT_DBFS - segment.dBFS)
            script_audio_segments.append(segment)

        if not script_audio_segments:
            raise RuntimeError(f"{provider_name} returned no audio segments")

        combined_audio = script_audio_segments[0]
        spacer = AudioSegment.silent(duration=SEGMENT_SILENCE_MS, frame_rate=24000)
        for segment in script_audio_segments[1:]:
            combined_audio += spacer
            combined_audio += segment
        combined_audio.export(str(voice_path), **get_audio_export_kwargs(output_format))

        file_size_kb = voice_path.stat().st_size / 1024
        logger.info(f"✅ Voice generated successfully! ({file_size_kb:.1f} KB)")
        save_voice_metadata(voice_path, prompt, sample_ref_text, provider_name)
        return voice_path
    except Exception as error:
        logger.error(f"Error generating voice: {error}")
        raise


def generate_voice_mlx(prompt: str, voice_name: str, output_dir: Optional[Path],
                       force: bool = False, output_format: str = "m4a") -> Path:
    return generate_voice_with_backend(
        "mlx",
        MlxBackend(DEFAULT_MLX_VOICEDESIGN_MODEL),
        prompt,
        voice_name,
        output_dir,
        force,
        output_format,
    )


def generate_voice_replicate(prompt: str, voice_name: str, output_dir: Optional[Path],
                             force: bool = False, output_format: str = "m4a") -> Path:
    return generate_voice_with_backend(
        "replicate",
        ReplicateBackend(),
        prompt,
        voice_name,
        output_dir,
        force,
        output_format,
    )


def generate_voice_alibaba(prompt: str, voice_name: str, output_dir: Optional[Path],
                           model: str = DEFAULT_ALIBABA_MODEL, force: bool = False,
                           output_format: str = "m4a") -> Path:
    return generate_voice_with_backend(
        "alibaba",
        AlibabaBackend(model),
        prompt,
        voice_name,
        output_dir,
        force,
        output_format,
    )


def list_voices(output_dir: Optional[Path] = None):
    """List all generated voices."""
    if output_dir is None:
        output_dir = get_voice_cache_dir()
    else:
        output_dir = Path(output_dir)
    
    if not output_dir.exists():
        logger.info(f"No voices found in: {output_dir}")
        return
    
    voices = []
    for ext in SUPPORTED_VOICE_EXTENSIONS:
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
    
    input_ext = audio_file.suffix.lower()
    if input_ext not in SUPPORTED_VOICE_EXTENSIONS:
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
    save_voice_metadata(voice_path, voice_prompt, get_sample_ref_text(), "cloned")
    
    return voice_path


def main():
    parser = argparse.ArgumentParser(
        description="Generate voice samples for audiobook creation using various TTS providers",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Generate using MLX (local, Apple Silicon only - default)
  python generate_voice.py --prompt "A deep male voice with British accent" --name narrator

  # Generate using Replicate (cloud)
  python generate_voice.py --prompt "A deep male voice with British accent" --name narrator --type replicate

  # Generate using Alibaba Cloud (hosted)
  python generate_voice.py --prompt "A deep male voice with British accent" --name narrator --type alibaba

  # Clone from existing audio file (e.g., your own recording)
  python generate_voice.py --clone ~/recordings/my_voice.m4a --name my_narrator

  # Generate with custom output directory
  python generate_voice.py --prompt "Female voice, warm and friendly" --name alice --output-dir ./my_voices

  # List all generated voices
  python generate_voice.py --list

  # Delete a voice
  python generate_voice.py --delete narrator

  # Force regenerate an existing voice
  python generate_voice.py --prompt "A deep male voice" --name narrator --force

Environment Variables:
  For MLX (local):      No API key needed (runs locally on Apple Silicon)
  
  For Replicate:        REPLICATE_API_TOKEN required
                        Get token at: https://replicate.com/account/api-tokens
  
  For Alibaba Cloud:    DASHSCOPE_API_KEY required
                        Get key at: https://www.alibabacloud.com/help/en/model-studio/getting-started/first-api-call-to-qwen
        """
    )
    
    parser.add_argument(
        "--type", "-t",
        dest="provider",
        type=str,
        default="mlx",
        choices=["mlx", "replicate", "alibaba"],
        help="TTS backend type to use (default: mlx)"
    )
    parser.add_argument(
        "--prompt", "-p",
        type=str,
        help="Voice description/prompt for generation. Optional in --clone mode."
    )
    parser.add_argument(
        "--name", "-n",
        type=str,
        help="Name to save the voice as (e.g., 'narrator', 'alice'). Required for generate and clone."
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
        help="Clone from existing audio file. Usage: generate_voice.py --clone /path/to/audio.m4a --name voice_name"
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
        if not args.name:
            parser.error("--name / -n is required when using --clone")
        
        print("\n" + "=" * 60)
        print("VOICE CLONING MODE")
        print("=" * 60)
        print(f"\nSource audio: {args.clone}")
        print(f"Voice name: {args.name}")
        print("\nThe reference text that should have been spoken:")
        print("-" * 60)
        for idx, (style_instruction, line_text) in enumerate(get_sample_script_items(), 1):
            print(f"{idx:02d}. [{style_instruction}] {line_text}")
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
            voice_path = clone_voice(args.clone, args.name, args.output_dir,
                                     args.prompt, args.force)
            
            print("\n" + "=" * 60)
            print("VOICE CLONED SUCCESSFULLY")
            print("=" * 60)
            print(f"\nVoice file: {voice_path}")
            print("\nTo use this voice in voice_config.json:")
            print(f'  "ref_audio": "{voice_path}"')
            print()
            
        except Exception as e:
            logger.error(f"Failed to clone voice: {e}")
            sys.exit(1)
        return
    
    # Validate required arguments for generate
    if not args.prompt or not args.name:
        parser.error("--prompt / -p and --name / -n are required (unless using --list, --delete, or --clone)")
    
    # Generate voice based on provider
    try:
        if args.provider == "mlx":
            voice_path = generate_voice_mlx(args.prompt, args.name, args.output_dir, args.force, args.format)
        elif args.provider == "replicate":
            voice_path = generate_voice_replicate(args.prompt, args.name, args.output_dir, args.force, args.format)
        elif args.provider == "alibaba":
            model = args.model or DEFAULT_ALIBABA_MODEL
            voice_path = generate_voice_alibaba(args.prompt, args.name, args.output_dir, model, args.force, args.format)
        else:
            parser.error(f"Unknown provider: {args.provider}")
        
        # Print success output
        print("\n" + "=" * 60)
        print("VOICE GENERATED SUCCESSFULLY")
        print("=" * 60)
        print(f"\nProvider: {args.provider}")
        print(f"Voice file: {voice_path}")
        print(f"Voice name: {args.name}")
        print("\nTo play the voice sample:")
        print(f"  afplay {voice_path}")
        print("\nTo use this voice in voice_config.json:")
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
