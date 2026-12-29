"""Speech in and out.

out: ElevenLabs (cloud, natural voice) -> falls back to the Windows built-in voice (offline).
in:  audio recorded by the panel's push-to-talk -> faster-whisper on this computer (offline).
Speaking never blocks the robot: a background thread plays queued sentences.
"""
import json
import os
import queue
import subprocess
import threading
import urllib.request

ELEVEN_VOICE = os.environ.get("ELEVENLABS_VOICE", "EXAVITQu4vr4xnSDxMaL")   # "Sarah - mature, reassuring"
ELEVEN_MODEL = os.environ.get("ELEVENLABS_MODEL", "eleven_flash_v2_5")
_q: "queue.Queue[str]" = queue.Queue()
_started = False
last_engine = {"name": None}


def _eleven(text: str) -> bool:
    key = os.environ.get("ELEVENLABS_API_KEY")
    if not key:
        return False
    try:
        import numpy as np
        import sounddevice as sd
        req = urllib.request.Request(
            f"https://api.elevenlabs.io/v1/text-to-speech/{ELEVEN_VOICE}?output_format=pcm_16000",
            data=json.dumps({"text": text, "model_id": ELEVEN_MODEL}).encode(),
            headers={"xi-api-key": key, "Content-Type": "application/json", "Accept": "audio/pcm"})
        pcm = urllib.request.urlopen(req, timeout=8).read()
        sd.play(np.frombuffer(pcm, dtype=np.int16), 16000, blocking=True)
        last_engine["name"] = "elevenlabs"
        return True
    except Exception:
        return False


# The words come from people and language models, so they are never part of the script: PowerShell also
# ends a string at curly quotes, and escaping is easy to get wrong. The script reads them as data instead.
_SAPI = ("$ErrorActionPreference = 'Stop'; Add-Type -AssemblyName System.Speech; "
         "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
         "if ($env:SIP_TTS_PATH) { $s.SetOutputToWaveFile($env:SIP_TTS_PATH) } else { $s.Rate = -1 }; "
         "$s.Speak($env:SIP_TTS_TEXT); $s.Dispose()")


def _sapi(text: str, path: str = "") -> bool:
    """Windows SAPI voice, no network: speak aloud, or into a WAV file when a path is given."""
    if os.name != "nt":
        return False
    try:
        r = subprocess.run(["powershell", "-NoProfile", "-Command", _SAPI], timeout=30, capture_output=True,
                           env={**os.environ, "SIP_TTS_TEXT": text.replace("\0", " "), "SIP_TTS_PATH": path})
        return r.returncode == 0
    except Exception:
        return False


def _offline(text: str) -> bool:
    if not _sapi(text):
        return False
    last_engine["name"] = "offline"
    return True


def _worker() -> None:
    while True:
        text = _q.get()
        if not _eleven(text):
            _offline(text)


def speak(text: str) -> None:
    global _started
    if os.environ.get("SIP_VOICE", "1") != "1" or not text:
        return
    if not _started:
        threading.Thread(target=_worker, daemon=True).start()
        _started = True
    _q.put(text)


_whisper = {}


def _to_pcm16k(audio_bytes: bytes) -> "np.ndarray":
    """Browser recording (webm/ogg/wav) -> 16 kHz mono float32, via the bundled ffmpeg (no PyAV)."""
    import numpy as np
    import shutil
    ff = shutil.which("ffmpeg")
    if not ff:
        import imageio_ffmpeg
        ff = imageio_ffmpeg.get_ffmpeg_exe()
    r = subprocess.run([ff, "-hide_banner", "-loglevel", "error", "-i", "pipe:0", "-f", "s16le", "-ac", "1",
                        "-ar", "16000", "pipe:1"], input=audio_bytes, capture_output=True, timeout=30)
    return np.frombuffer(r.stdout, dtype=np.int16).astype(np.float32) / 32768.0


def transcribe(audio_bytes: bytes, suffix: str = ".webm") -> str:
    """Local speech-to-text (faster-whisper 'base.en', CPU int8)."""
    from faster_whisper import WhisperModel
    if "m" not in _whisper:
        _whisper["m"] = WhisperModel(os.environ.get("SIP_WHISPER", "base.en"), device="cpu", compute_type="int8")
    audio = _to_pcm16k(audio_bytes)
    if audio.size < 1600:           # less than 0.1 s: nothing said
        return ""
    segs, _ = _whisper["m"].transcribe(audio, language="en", vad_filter=True)
    return " ".join(s.text.strip() for s in segs).strip()

def synth_wav(text: str, path: str) -> bool:
    """Write the robot's voice for `text` to a 16 kHz mono WAV (for the video). ElevenLabs, else offline."""
    import wave
    key = os.environ.get("ELEVENLABS_API_KEY")
    if key:
        try:
            req = urllib.request.Request(
                f"https://api.elevenlabs.io/v1/text-to-speech/{ELEVEN_VOICE}?output_format=pcm_16000",
                data=json.dumps({"text": text, "model_id": ELEVEN_MODEL}).encode(),
                headers={"xi-api-key": key, "Content-Type": "application/json", "Accept": "audio/pcm"})
            pcm = urllib.request.urlopen(req, timeout=10).read()
            with wave.open(path, "wb") as w:
                w.setnchannels(1), w.setsampwidth(2), w.setframerate(16000), w.writeframes(pcm)
            return True
        except Exception:
            pass
    if os.name == "nt":
        return _sapi(text, path) and os.path.exists(path)
    import shutil
    if shutil.which("espeak-ng"):                      # Linux offline voice (cloud demo machine)
        r = subprocess.run(["espeak-ng", "-v", "en-gb", "-s", "150", "-w", path, text], capture_output=True, timeout=30)
        return r.returncode == 0 and os.path.exists(path)
    return False
