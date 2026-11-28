"""
Preprocessing Module for Multi-Branch Speech Deepfake Detection System
Handles audio loading, 16kHz resampling, mono conversion, 4-second normalization,
and synthetic demo audio synthesis.
"""

import io
import wave
import numpy as np
import soundfile as sf
import librosa
import subprocess
import tempfile
from pathlib import Path


class AudioTooShortError(ValueError):
    """Raised when decoded speech is silent or shorter than half a second."""


def load_audio_16k(audio_source, target_sr=16000):
    """Decode a path, uploaded file, byte string, or array to mono float32 at 16 kHz."""
    if isinstance(audio_source, np.ndarray):
        wav = np.asarray(audio_source, dtype=np.float32)
        if wav.ndim > 1:
            wav = wav.mean(axis=1)
        return wav.astype(np.float32, copy=False), target_sr, target_sr, len(wav) / target_sr

    source_name = getattr(audio_source, "name", str(audio_source))
    if hasattr(audio_source, "read"):
        if hasattr(audio_source, "seek"):
            audio_source.seek(0)
        audio_bytes = audio_source.read()
    elif isinstance(audio_source, (bytes, bytearray)):
        audio_bytes = bytes(audio_source)
    else:
        audio_bytes = None

    try:
        src = io.BytesIO(audio_bytes) if audio_bytes is not None else str(audio_source)
        data, orig_sr = sf.read(src, dtype="float32", always_2d=False)
        if data.ndim > 1:
            data = data.mean(axis=1)
        wav = np.asarray(data, dtype=np.float32)
        duration = len(wav) / orig_sr if orig_sr else 0.0
        if orig_sr != target_sr:
            wav = librosa.resample(wav, orig_sr=orig_sr, target_sr=target_sr)
        return np.asarray(wav, dtype=np.float32), target_sr, int(orig_sr), duration
    except Exception as soundfile_error:
        if audio_bytes is None:
            try:
                audio_bytes = Path(audio_source).read_bytes()
            except Exception as read_error:
                raise ValueError(f"Could not read audio file: {read_error}") from soundfile_error
        try:
            import imageio_ffmpeg
            suffix = Path(source_name).suffix or ".audio"
            with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as temp_audio:
                temp_audio.write(audio_bytes)
                temp_audio_path = temp_audio.name
            try:
                converted = subprocess.run(
                    [imageio_ffmpeg.get_ffmpeg_exe(), "-hide_banner", "-loglevel", "error",
                     "-i", temp_audio_path, "-map", "0:a:0", "-vn", "-ac", "1", "-ar", str(target_sr),
                     "-acodec", "pcm_f32le", "-f", "wav", "pipe:1"],
                    stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True, timeout=90,
                )
            finally:
                Path(temp_audio_path).unlink(missing_ok=True)
            wav, decoded_sr = sf.read(io.BytesIO(converted.stdout), dtype="float32")
            if wav.ndim > 1:
                wav = wav.mean(axis=1)
            wav = np.asarray(wav, dtype=np.float32)
            return wav, target_sr, target_sr, len(wav) / decoded_sr
        except Exception as ffmpeg_error:
            details = getattr(ffmpeg_error, "stderr", b"")
            if isinstance(details, bytes):
                details = details.decode("utf-8", errors="replace")
            raise ValueError(
                "Could not decode this audio. Install imageio-ffmpeg and check that "
                f"the file contains an audio track. {details or ffmpeg_error}"
            ) from ffmpeg_error


def load_and_preprocess_audio(audio_source, target_sr=16000, target_duration=4.0, preserve_duration=False):
    """Decode and normalize audio; optionally preserve its duration for windowed analysis."""
    wav, _, orig_sr, orig_duration = load_audio_16k(audio_source, target_sr=target_sr)
    wav = np.asarray(wav, dtype=np.float32).reshape(-1)
    wav_raw = wav.copy()

    # Match the Colab pipeline before any padding or cropping.
    if wav.size:
        wav = wav - np.mean(wav, dtype=np.float64)
        wav, _ = librosa.effects.trim(wav, top_db=25)
    peak = float(np.max(np.abs(wav))) if wav.size else 0.0
    if peak <= 1e-6 or len(wav) < int(target_sr * 0.5):
        raise AudioTooShortError("Recording too short or silent — please speak for 2–4 seconds.")
    wav = (wav / peak).astype(np.float32)

    if preserve_duration:
        wav_out = wav
    else:
        # Strict training-window length, applied after DC removal, trim, and normalization.
        max_len = int(target_sr * target_duration)
        if len(wav) > max_len:
            wav_out = wav[:max_len]
        else:
            wav_out = np.pad(wav, (0, max_len - len(wav)), mode="constant")
    wav_out = wav_out.astype(np.float32, copy=False)
    wav_bytes = convert_to_wav_bytes(wav_out, target_sr)
    return wav_out, wav_raw, orig_sr, orig_duration, wav_bytes


def convert_to_wav_bytes(wav_array, sr=16000):
    """
    Converts float32 numpy audio array to standard 16-bit PCM WAV bytes.
    """
    bio = io.BytesIO()
    # Ensure values in [-1, 1]
    clamped = np.clip(wav_array, -1.0, 1.0)
    int16_data = (clamped * 32767.0).astype(np.int16)
    
    with wave.open(bio, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(int16_data.tobytes())
        
    return bio.getvalue()


def generate_synthetic_demo_clip(clip_type="synthetic_spoof", sr=16000, duration=4.0):
    """
    Generates realistic speech-like demo signals:
      - 'synthetic_spoof': Emulates neural TTS / vocoder cloned audio with an unnatural
        phase transition and frequency discontinuity (splice at ~2.84s).
      - 'bonafide_human': Emulates natural voiced speech with human vibrato, formant resonances,
        breathiness, and continuous harmonic coherence.
        
    Returns:
        wav_4s (np.ndarray): 64000-sample audio array
        sr (int): 16000
        duration (float): 4.0
        wav_bytes (bytes): WAV bytes for player
    """
    total_samples = int(sr * duration)
    t = np.linspace(0, duration, total_samples, endpoint=False)
    
    if clip_type == "synthetic_spoof":
        # Multi-formant speech synthesis with neural vocoder artifacts
        # Base pitch F0 ~ 130 Hz with robotic flatness
        f0 = 130.0
        # Formants F1 ~ 500 Hz, F2 ~ 1500 Hz, F3 ~ 2500 Hz
        signal = (
            0.45 * np.sin(2 * np.pi * f0 * t) +
            0.25 * np.sin(2 * np.pi * 2 * f0 * t) +
            0.15 * np.sin(2 * np.pi * 3 * f0 * t) +
            0.10 * np.sin(2 * np.pi * 500 * t) * np.exp(-((t % 0.3) / 0.1)) +
            0.08 * np.sin(2 * np.pi * 1500 * t) * np.exp(-((t % 0.25) / 0.08)) +
            0.04 * np.sin(2 * np.pi * 2500 * t) * np.exp(-((t % 0.2) / 0.05))
        )
        
        # Syllabic envelope modulation (approx 3 syllables per sec)
        syllable_env = 0.5 + 0.5 * np.sin(2 * np.pi * 2.8 * t)
        signal = signal * syllable_env
        
        # Inject artificial vocoder high-frequency buzz (common in HiFi-GAN / MelGAN artifacts)
        vocoder_buzz = 0.03 * np.sin(2 * np.pi * 3800 * t)
        signal += vocoder_buzz
        
        # Inject prominent temporal break & splice discontinuity at t = 2.84s (sample 45,440)
        splice_idx = int(2.84 * sr)
        splice_len = int(0.08 * sr)  # 80ms discontinuity
        if splice_idx + splice_len < total_samples:
            # Abrupt phase shift and amplitude glitch
            signal[splice_idx : splice_idx + splice_len] = (
                0.8 * np.sin(2 * np.pi * 240 * t[splice_idx : splice_idx + splice_len] + np.pi) +
                0.2 * np.random.normal(0, 0.15, splice_len)
            )
            # Add secondary acoustic anomaly at t = 3.32s
            anomaly_idx = int(3.32 * sr)
            anom_len = int(0.05 * sr)
            if anomaly_idx + anom_len < total_samples:
                signal[anomaly_idx : anomaly_idx + anom_len] += 0.4 * np.sin(2 * np.pi * 880 * t[anomaly_idx : anomaly_idx + anom_len])
                
    else:  # bonafide_human
        # Natural human speech: dynamic pitch contour (micro-prosody)
        # F0 vibrato ~ 5 Hz modulation
        f0_contour = 145.0 + 12.0 * np.sin(2 * np.pi * 1.2 * t) + 3.0 * np.sin(2 * np.pi * 5.0 * t)
        phase = 2 * np.pi * np.cumsum(f0_contour) / sr
        
        # Natural vowel formants with smoothly evolving vowel transitions (A-E-I-O-U)
        f1_track = 600.0 + 200.0 * np.sin(2 * np.pi * 0.8 * t)
        f2_track = 1700.0 + 400.0 * np.cos(2 * np.pi * 0.8 * t)
        
        signal = (
            0.40 * np.sin(phase) +
            0.22 * np.sin(2 * phase) +
            0.14 * np.sin(3 * phase) +
            0.08 * np.sin(4 * phase) +
            0.12 * np.sin(2 * np.pi * f1_track * t) * (0.6 + 0.4 * np.sin(2 * np.pi * 3 * t)) +
            0.08 * np.sin(2 * np.pi * f2_track * t) * (0.5 + 0.5 * np.cos(2 * np.pi * 2.5 * t))
        )
        
        # Natural breath pause around t = 2.0s
        pause_env = 1.0 - 0.7 * np.exp(-((t - 2.0) ** 2) / 0.08)
        # Syllabic envelope
        syllables = np.clip(0.6 + 0.4 * np.sin(2 * np.pi * 2.2 * t) * np.sin(2 * np.pi * 4.4 * t), 0.1, 1.0)
        signal = signal * pause_env * syllables
        
        # Natural subtle air turbulence / aspiration noise
        aspiration = np.random.normal(0, 0.015, total_samples) * (pause_env * syllables)
        signal += aspiration

    # Normalize to [-0.95, 0.95]
    peak = np.max(np.abs(signal))
    if peak > 1e-4:
        signal = (signal / peak) * 0.95
        
    signal = signal.astype(np.float32)
    wav_bytes = convert_to_wav_bytes(signal, sr)
    return signal, sr, duration, wav_bytes

