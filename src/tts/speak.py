"""
Stage: Text -> Speech.

Uses pyttsx3, which drives the OS's native speech engine (NSSpeechSynthesizer
on macOS via `say`), so speech generation works fully offline with no API
key and no network dependency — appropriate for a real-time demo. Output is
a real synthesized .wav file that the frontend can play back and replay.

Note: on macOS, pyttsx3's nsss driver actually writes AIFF-C data even when
given a ".wav" path (a quirk of NSSpeechSynthesizer, not a pyttsx3 option).
Browsers won't reliably play that, so we re-encode to real 16-bit PCM WAV
with the OS's built-in `afconvert` (no ffmpeg dependency needed).
"""
from __future__ import annotations

import hashlib
import shutil
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
AUDIO_CACHE_DIR = ROOT / "data" / "audio_cache"


def _cache_key(text: str, rate: int) -> str:
    h = hashlib.sha256(f"{text}|{rate}".encode()).hexdigest()[:16]
    return f"{h}.wav"


def synthesize(text: str, rate: int = 175) -> Path:
    """Synthesize `text` to a real PCM .wav file and return its path.

    Results are cached by (text, rate) so replaying the same sentence does
    not re-invoke the speech engine.
    """
    AUDIO_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    out_path = AUDIO_CACHE_DIR / _cache_key(text, rate)
    if out_path.exists():
        return out_path

    import pyttsx3

    with tempfile.TemporaryDirectory() as tmpdir:
        raw_path = Path(tmpdir) / "raw_output.wav"  # actually AIFF-C, see note above

        engine = pyttsx3.init()
        engine.setProperty("rate", rate)
        engine.save_to_file(text, str(raw_path))
        engine.runAndWait()
        engine.stop()

        if not raw_path.exists() or raw_path.stat().st_size == 0:
            raise RuntimeError(f"TTS engine failed to produce audio for: {text!r}")

        if shutil.which("afconvert"):
            subprocess.run(
                ["afconvert", "-f", "WAVE", "-d", "LEI16@22050", str(raw_path), str(out_path)],
                check=True,
                capture_output=True,
            )
        else:
            shutil.copy(raw_path, out_path)

    if not out_path.exists() or out_path.stat().st_size == 0:
        raise RuntimeError(f"Failed to produce final WAV audio for: {text!r}")

    return out_path
