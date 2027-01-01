"""Studio voiceover synthesis (edge-tts), subtle SFX bed mixing, and MP4 AAC muxing."""

from __future__ import annotations

import asyncio
import os
import subprocess
import tempfile
import wave
from pathlib import Path

import imageio_ffmpeg
import numpy as np

SAMPLE_RATE = 44_100

VOICE_ALIASES: dict[str, str] = {
    "auto": "en-US-AndrewMultilingualNeural",
    "us": "en-US-AndrewMultilingualNeural",
    "uk": "en-GB-RyanNeural",
    "gb": "en-GB-RyanNeural",
    "female": "en-GB-SoniaNeural",
}


def resolve_voice(voice_opt: str | None) -> str | None:
    """Resolve a friendly voice alias or explicit edge-tts voice ID."""
    if voice_opt is None:
        return None
    cleaned = voice_opt.strip()
    if not cleaned:
        return None
    lower = cleaned.lower()
    if lower in {"none", "off", "false", "silent"}:
        return None
    return VOICE_ALIASES.get(lower, cleaned)


def _decode_mp3_to_pcm(mp3_path: Path, sample_rate: int = SAMPLE_RATE) -> np.ndarray | None:
    """Decode an audio file to mono float32 PCM [-1, 1] via bundled FFmpeg."""
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        wav_path = Path(tmp.name)
    try:
        proc = subprocess.run(
            [
                ffmpeg,
                "-y",
                "-v",
                "error",
                "-i",
                str(mp3_path),
                "-ar",
                str(sample_rate),
                "-ac",
                "1",
                "-f",
                "wav",
                str(wav_path),
            ],
            capture_output=True,
            text=True,
            timeout=20,
            check=False,
        )
        if proc.returncode != 0 or not wav_path.is_file() or wav_path.stat().st_size < 44:
            return None
        with wave.open(str(wav_path), "rb") as wf:
            frames = wf.readframes(wf.getnframes())
            samples = np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0
        # Trim very quiet leading/trailing silence for tight pacing.
        return _trim_silence(samples, sample_rate=sample_rate)
    except Exception:
        return None
    finally:
        try:
            wav_path.unlink(missing_ok=True)
        except OSError:
            pass


def _trim_silence(samples: np.ndarray, sample_rate: int = SAMPLE_RATE, threshold: float = 0.008) -> np.ndarray:
    if samples.size == 0:
        return samples
    active = np.flatnonzero(np.abs(samples) > threshold)
    if active.size == 0:
        return samples
    pad = int(0.06 * sample_rate)
    start = max(0, int(active[0]) - pad)
    end = min(samples.size, int(active[-1]) + pad)
    return samples[start:end]


async def _synthesize_one_async(
    idx: int,
    line: str,
    voice: str,
    temp_dir: Path,
    rate: str,
) -> Path:
    import edge_tts

    out_path = temp_dir / f"scene_{idx:02d}.mp3"
    text = line.strip()
    if not text:
        return out_path
    comm = edge_tts.Communicate(text, voice, rate=rate)
    await comm.save(str(out_path))
    return out_path


async def _synthesize_all_async(
    lines: list[str],
    voice: str,
    temp_dir: Path,
    rate: str = "+4%",
) -> list[Path]:
    tasks = [
        _synthesize_one_async(idx, line, voice, temp_dir, rate)
        for idx, line in enumerate(lines)
    ]
    return list(await asyncio.gather(*tasks))


def synthesize_scene_voices(
    lines: list[str],
    voice: str,
    timeout_sec: float = 45.0,
    sample_rate: int = SAMPLE_RATE,
) -> list[np.ndarray] | None:
    """Synthesize spoken narration for each scene; returns None cleanly on failure."""
    if not lines or not voice:
        return None
    try:
        import edge_tts  # noqa: F401
    except ImportError:
        return None

    try:
        with tempfile.TemporaryDirectory(prefix="repo_promo_tts_") as tmp:
            temp_dir = Path(tmp)
            coro = _synthesize_all_async(lines, voice, temp_dir)
            mp3_paths = asyncio.run(asyncio.wait_for(coro, timeout=timeout_sec))
            clips: list[np.ndarray] = []
            for path in mp3_paths:
                if path.is_file() and path.stat().st_size > 200:
                    pcm = _decode_mp3_to_pcm(path, sample_rate=sample_rate)
                    if pcm is None or pcm.size == 0:
                        return None
                    clips.append(pcm)
                else:
                    clips.append(np.zeros(0, dtype=np.float32))
            return clips if len(clips) == len(lines) else None
    except Exception:
        return None


def compute_scene_durations(
    voice_clips: list[np.ndarray] | None,
    base_durations: tuple[tuple[str, float], ...],
    sample_rate: int = SAMPLE_RATE,
) -> list[tuple[str, float]]:
    """Size each scene to fit its voiceover clip comfortably with natural breathing room."""
    if not voice_clips or len(voice_clips) != len(base_durations):
        return list(base_durations)

    adjusted: list[tuple[str, float]] = []
    for (name, min_sec), clip in zip(base_durations, voice_clips):
        clip_sec = clip.size / float(sample_rate) if clip.size > 0 else 0.0
        target = max(min_sec, round(clip_sec + 0.72, 1))
        adjusted.append((name, target))
    return adjusted


def _add_soft_pad(
    buf_l: np.ndarray,
    buf_r: np.ndarray,
    start_sec: float,
    dur_sec: float,
    sample_rate: int,
    gain: float = 0.038,
) -> None:
    """Layer a calm warm major-ninth pad chord (low-volume studio underscore)."""
    n = int(dur_sec * sample_rate)
    start = int(start_sec * sample_rate)
    if n <= 0 or start >= buf_l.size:
        return
    end = min(buf_l.size, start + n)
    count = end - start
    t = np.arange(count, dtype=np.float32) / float(sample_rate)

    # Smooth fade in/out envelope
    env = np.ones(count, dtype=np.float32)
    attack = min(count, int(0.8 * sample_rate))
    release = min(count, int(1.1 * sample_rate))
    if attack > 0:
        env[:attack] = np.linspace(0.0, 1.0, attack, dtype=np.float32) ** 1.6
    if release > 0:
        env[-release:] = np.minimum(
            env[-release:],
            np.linspace(1.0, 0.0, release, dtype=np.float32) ** 1.6,
        )

    # Warm Cmaj9 voicing tuned gently for studio narration clarity
    freqs = (130.81, 196.00, 246.94, 293.66, 329.63)
    sig_l = np.zeros(count, dtype=np.float32)
    sig_r = np.zeros(count, dtype=np.float32)
    for idx, f in enumerate(freqs):
        detune = 0.18 if idx % 2 == 0 else -0.18
        weight = 0.34 if idx == 0 else 0.165
        sig_l += weight * np.sin(2.0 * np.pi * f * t)
        sig_r += weight * np.sin(2.0 * np.pi * (f + detune) * t)

    buf_l[start:end] += sig_l * env * gain
    buf_r[start:end] += sig_r * env * gain


def _add_tactile_click(
    buf_l: np.ndarray,
    buf_r: np.ndarray,
    at_sec: float,
    sample_rate: int,
    freq: float = 980.0,
    gain: float = 0.055,
) -> None:
    """Layer a crisp, damped 22ms UI tick for visual state completions."""
    n = int(0.022 * sample_rate)
    start = int(at_sec * sample_rate)
    if start < 0 or start >= buf_l.size or n <= 0:
        return
    end = min(buf_l.size, start + n)
    count = end - start
    t = np.arange(count, dtype=np.float32) / float(sample_rate)
    env = np.exp(-t * 170.0)
    tick = (np.sin(2.0 * np.pi * freq * t) + 0.35 * np.sin(2.0 * np.pi * (freq * 1.92) * t)) * env * gain
    buf_l[start:end] += tick
    buf_r[start:end] += tick


def _add_cut_breath(
    buf_l: np.ndarray,
    buf_r: np.ndarray,
    at_sec: float,
    sample_rate: int,
    gain: float = 0.018,
) -> None:
    """Layer a subtle 140ms low-frequency transition swoosh on scene cuts."""
    n = int(0.14 * sample_rate)
    start = max(0, int(at_sec * sample_rate) - n // 2)
    if start >= buf_l.size:
        return
    end = min(buf_l.size, start + n)
    count = end - start
    if count < 10:
        return
    rng = np.random.default_rng(int(at_sec * 1000) + 17)
    noise = rng.normal(0.0, 1.0, count).astype(np.float32)
    # Simple moving-average low-pass filter for silky warmth
    kernel = np.ones(18, dtype=np.float32) / 18.0
    smooth = np.convolve(noise, kernel, mode="same")
    env = np.sin(np.linspace(0.0, np.pi, count, dtype=np.float32)) ** 2
    sig = smooth * env * gain
    buf_l[start:end] += sig
    buf_r[start:end] += sig


def mix_studio_audio(
    scene_durations: list[tuple[str, float]],
    voice_clips: list[np.ndarray] | None = None,
    sample_rate: int = SAMPLE_RATE,
) -> np.ndarray:
    """Mix scene-aligned voiceover with subtle studio pad and tactile UI SFX."""
    total_sec = sum(sec for _, sec in scene_durations)
    total_samples = max(1, int(round(total_sec * sample_rate)))
    sfx_l = np.zeros(total_samples, dtype=np.float32)
    sfx_r = np.zeros(total_samples, dtype=np.float32)
    voice_bus = np.zeros(total_samples, dtype=np.float32)

    # Subtle ambient pad spanning the video
    _add_soft_pad(sfx_l, sfx_r, 0.0, total_sec, sample_rate, gain=0.032)

    offset_sec = 0.0
    for idx, (name, dur) in enumerate(scene_durations):
        if idx > 0:
            _add_cut_breath(sfx_l, sfx_r, offset_sec, sample_rate)

        # Gentle tactile beats synced to visual scene choreography
        if name == "pipeline":
            for beat in (0.28, 0.46, 0.64, 0.80):
                _add_tactile_click(sfx_l, sfx_r, offset_sec + dur * beat, sample_rate, freq=1080.0, gain=0.036)
        elif name == "storyboard":
            for beat in (0.26, 0.50, 0.74):
                _add_tactile_click(sfx_l, sfx_r, offset_sec + dur * beat, sample_rate, freq=820.0, gain=0.028)
        elif name == "showcase":
            for beat in (0.34, 0.66):
                _add_tactile_click(sfx_l, sfx_r, offset_sec + dur * beat, sample_rate, freq=920.0, gain=0.034)
        elif name == "outro":
            _add_tactile_click(sfx_l, sfx_r, offset_sec + dur * 0.20, sample_rate, freq=660.0, gain=0.032)

        if voice_clips and idx < len(voice_clips):
            clip = voice_clips[idx]
            if clip.size > 0:
                peak = float(np.max(np.abs(clip)))
                norm = clip * (0.82 / peak) if peak > 1e-4 else clip
                v_start = int((offset_sec + 0.24) * sample_rate)
                v_end = min(total_samples, v_start + norm.size)
                if v_end > v_start:
                    voice_bus[v_start:v_end] += norm[: v_end - v_start]

        offset_sec += dur

    # Duck the ambient SFX smoothly wherever voiceover is speaking
    has_voice = voice_clips is not None and any(c.size > 0 for c in voice_clips)
    if has_voice:
        duck_win = max(1, int(0.12 * sample_rate))
        voice_env = np.convolve(np.abs(voice_bus), np.ones(duck_win, dtype=np.float32) / duck_win, mode="same")
        duck = np.clip(1.0 - np.clip(voice_env * 8.0, 0.0, 1.0) * 0.68, 0.30, 1.0)
        sfx_l *= duck
        sfx_r *= duck

    mix_l = np.tanh((voice_bus + sfx_l) * 1.04) * 0.92
    mix_r = np.tanh((voice_bus + sfx_r) * 1.04) * 0.92

    stereo = np.empty((total_samples, 2), dtype=np.int16)
    stereo[:, 0] = np.clip(mix_l * 32767.0, -32768.0, 32767.0).astype(np.int16)
    stereo[:, 1] = np.clip(mix_r * 32767.0, -32768.0, 32767.0).astype(np.int16)
    return stereo


def mux_audio_into_mp4(video_path: Path, audio_pcm: np.ndarray, sample_rate: int = SAMPLE_RATE) -> bool:
    """Mux stereo int16 PCM into an existing MP4 as 192 kbps AAC with faststart."""
    if not video_path.is_file() or audio_pcm.size == 0:
        return False

    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as wav_tmp:
        wav_path = Path(wav_tmp.name)
    out_tmp = video_path.with_name(f".{video_path.stem}.muxed.mp4")

    try:
        with wave.open(str(wav_path), "wb") as wf:
            wf.setnchannels(2)
            wf.setsampwidth(2)
            wf.setframerate(sample_rate)
            wf.writeframes(audio_pcm.tobytes())

        proc = subprocess.run(
            [
                ffmpeg,
                "-y",
                "-v",
                "error",
                "-i",
                str(video_path),
                "-i",
                str(wav_path),
                "-map",
                "0:v:0",
                "-map",
                "1:a:0",
                "-c:v",
                "copy",
                "-c:a",
                "aac",
                "-b:a",
                "192k",
                "-ar",
                str(sample_rate),
                "-ac",
                "2",
                "-movflags",
                "+faststart",
                "-shortest",
                str(out_tmp),
            ],
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
        if proc.returncode != 0 or not out_tmp.is_file() or out_tmp.stat().st_size < 1000:
            return False
        os.replace(out_tmp, video_path)
        return True
    except Exception:
        return False
    finally:
        try:
            wav_path.unlink(missing_ok=True)
        except OSError:
            pass
        try:
            out_tmp.unlink(missing_ok=True)
        except OSError:
            pass
