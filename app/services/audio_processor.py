"""
audio_processor.py
Transcribes audio files using Whisper and optionally chunks the transcript.
"""

import os
from pathlib import Path
from typing import List

import whisper  # pip install openai-whisper

# Load a small Whisper model for speed
# (tiny, base, small, medium, large) — pick 'small' for hackathon
_model_cache = {}

def _get_whisper_model(model_name: str = "small"):
    """
    Loads (and caches) a Whisper model.
    """
    if model_name not in _model_cache:
        _model_cache[model_name] = whisper.load_model(model_name)
    return _model_cache[model_name]


def transcribe_audio(audio_path: str, model_name: str = "small") -> str:
    """
    Transcribes an audio file using Whisper.
    Args:
        audio_path: path to audio file (wav, mp3, etc.)
        model_name: one of 'tiny', 'base', 'small', 'medium', 'large'
    Returns:
        Transcript text
    """
    if not os.path.exists(audio_path):
        raise FileNotFoundError(f"Audio file not found: {audio_path}")

    model = _get_whisper_model(model_name)
    result = model.transcribe(audio_path)
    return result["text"].strip()


def chunk_transcript(text: str, chunk_size: int = 500, overlap: int = 50) -> List[str]:
    """
    Splits transcript text into overlapping chunks for embedding or summarization.
    """
    if not text:
        return []

    chunks = []
    start = 0
    text_length = len(text)

    while start < text_length:
        end = start + chunk_size
        chunk = text[start:end]
        chunks.append(chunk.strip())
        start = end - overlap
        if start < 0:
            start = 0

    return chunks


if __name__ == "__main__":
    # Quick test
    sample_audio = Path(__file__).parent.parent.parent / "demo" / "sampleAudio.mp3"
    if sample_audio.exists():
        transcript = transcribe_audio(str(sample_audio))
        print("Transcript length:", len(transcript))
        chunks = chunk_transcript(transcript)
        print(f"Created {len(chunks)} chunks. First chunk:\n", chunks[0][:300])
    else:
        print("No sample.mp3 found. Put one in /demo to test.")
