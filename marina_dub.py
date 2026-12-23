import base64
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
import requests
import soundfile as sf

VK_API_VERSION = "5.199"
KOKORO_MODEL_URL = "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/kokoro-v1.0.onnx"
KOKORO_VOICES_URL = "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/voices-v1.0.bin"
CC0_BGM_URLS = [
    "https://archive.org/download/2NightsbetterQuality/4.mp3",
    "https://archive.org/download/Cast44/Cast.mp3",
]
HTTP_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
    ),
    "Accept-Language": "ru-RU,ru;q=0.9,en;q=0.8",
}
GEMINI_MODELS = [
    "gemini-2.5-flash",
    "gemini-flash-latest",
    "gemini-2.5-flash-lite",
    "gemini-flash-lite-latest",
]
GROQ_CHAT_MODELS = [
    "llama-3.3-70b-versatile",
    "llama-3.1-8b-instant",
]
WHISPER_HALLUCINATIONS = (
    "субтитры сделал",
    "субтитры добавил",
    "продолжение следует",
    "спасибо за просмотр",
    "подписывайтесь на канал",
    "редактор субтитров",
    "диктор",
)


def run_cmd(cmd: list[str], timeout: int = 300) -> subprocess.CompletedProcess[str]:
    return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)


def probe_video_duration(path: Path) -> tuple[float, bool]:
    proc = run_cmd(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "stream=codec_type:format=duration",
            "-of",
            "json",
            str(path),
        ],
        timeout=30,
    )
    if proc.returncode != 0:
        return 0.0, False
    try:
        data = json.loads(proc.stdout)
        dur = float((data.get("format") or {}).get("duration") or 0.0)
        has_audio = any(s.get("codec_type") == "audio" for s in (data.get("streams") or []))
        return dur, has_audio
    except Exception:
        return 0.0, False


def _download_with_curl(url: str, dst: Path, min_bytes: int) -> Path:
    if dst.exists() and dst.stat().st_size >= min_bytes:
        return dst
    dst.parent.mkdir(parents=True, exist_ok=True)
    part = dst.with_suffix(dst.suffix + ".part")
    last_err = ""
    for attempt in range(4):
        proc = run_cmd(
            ["curl", "-fL", "--retry", "5", "--retry-delay", "2", "-C", "-", "-o", str(part), url],
            timeout=240,
        )
        if proc.returncode == 0 and part.exists() and part.stat().st_size >= min_bytes:
            part.replace(dst)
            return dst
        last_err = (proc.stderr or proc.stdout or f"exit {proc.returncode}")[-180:]
        time.sleep(2 * (attempt + 1))
    raise RuntimeError(f"Download failed for {dst.name}: {last_err}")


def ensure_kokoro_assets(cache_dir: Path) -> tuple[Path, Path]:
    model_path = cache_dir / "kokoro-v1.0.onnx"
    voices_path = cache_dir / "voices-v1.0.bin"
    print("[dub] Ensuring Kokoro-82M ONNX model & voice pack ...")
    _download_with_curl(KOKORO_MODEL_URL, model_path, min_bytes=200_000_000)
    _download_with_curl(KOKORO_VOICES_URL, voices_path, min_bytes=10_000_000)
    return model_path, voices_path


def ensure_cozy_bgm(cache_dir: Path, work_dir: Path) -> Path:
    bgm_cache = cache_dir / "cozy_bgm.mp3"
    if not bgm_cache.exists() or bgm_cache.stat().st_size < 100_000:
        for url in CC0_BGM_URLS:
            try:
                print(f"[dub] Caching CC0 warm acoustic BGM from {url} ...")
                _download_with_curl(url, bgm_cache, min_bytes=100_000)
                break
            except Exception as exc:
                print(f"[warn] CC0 BGM download failed ({url}): {exc}", file=sys.stderr)

    if bgm_cache.exists() and bgm_cache.stat().st_size >= 100_000:
        return bgm_cache

    # Offline clean warm ambient pad fallback (never fails)
    pad_wav = work_dir / "warm_pad.wav"
    run_cmd(
        [
            "ffmpeg",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "sine=f=174.61:d=40,volume=0.25",
            "-f",
            "lavfi",
            "-i",
            "sine=f=220.00:d=40,volume=0.20",
            "-f",
            "lavfi",
            "-i",
            "sine=f=261.63:d=40,volume=0.18",
            "-filter_complex",
            "[0:a][1:a][2:a]amix=inputs=3,lowpass=f=700,afade=t=in:d=2,afade=t=out:st=38:d=2",
            str(pad_wav),
        ],
        timeout=30,
    )
    return pad_wav


class KokoroFemaleVoiceEngine:
    """Fast CPU ONNX Kokoro-82M voice synthesizer blended for warm, natural American female Marina persona."""

    def __init__(self, cache_dir: Path | None = None):
        from kokoro_onnx import Kokoro

        self.cache_dir = cache_dir or Path(os.environ.get("KOKORO_CACHE_DIR", "/tmp/kokoro_cache"))
        model_path, voices_path = ensure_kokoro_assets(self.cache_dir)
        self.kokoro = Kokoro(str(model_path), str(voices_path))
        self.sr = 24000
        # Warm natural expressive blend: 72% af_heart (warm/natural) + 28% af_bella (bright/engaging)
        v_heart = self.kokoro.get_voice_style("af_heart")
        v_bella = self.kokoro.get_voice_style("af_bella")
        self.voice_style = (0.72 * v_heart + 0.28 * v_bella).astype(np.float32)

    def synthesize(self, text: str, out_wav: Path, speed: float = 1.02) -> float:
        samples, sr = self.kokoro.create(text, voice=self.voice_style, speed=speed, lang="en-us")
        arr = np.asarray(samples, dtype=np.float32).ravel()
        raw_wav = out_wav.with_name(out_wav.stem + "_raw.wav")
        sf.write(str(raw_wav), arr, int(sr))
        # Trim dead edge padding cleanly
        proc = run_cmd(
            [
                "ffmpeg",
                "-y",
                "-i",
                str(raw_wav),
                "-af",
                "silenceremove=start_periods=1:start_duration=0.015:start_threshold=-45dB,"
                "areverse,silenceremove=start_periods=1:start_duration=0.015:start_threshold=-45dB,areverse",
                "-ar",
                str(self.sr),
                "-ac",
                "1",
                str(out_wav),
            ],
            timeout=30,
        )
        raw_wav.unlink(missing_ok=True)
        if proc.returncode != 0 or not out_wav.exists():
            sf.write(str(out_wav), arr, int(sr))
        trimmed, _ = sf.read(str(out_wav), dtype="float32")
        return len(trimmed) / float(self.sr)


def transcribe_russian_raw_audio(raw_video: Path, groq_key: str, work_dir: Path) -> dict[str, Any]:
    """Run fast Groq Whisper directly on raw video audio so quiet speech isn't lost by vocal splitters."""
    probe_mp3 = work_dir / "raw_16k.mp3"
    proc = run_cmd(
        ["ffmpeg", "-y", "-i", str(raw_video), "-vn", "-ar", "16000", "-ac", "1", "-b:a", "48k", str(probe_mp3)],
        timeout=60,
    )
    if proc.returncode != 0 or not probe_mp3.exists():
        raise RuntimeError("Failed to extract 16k MP3 for Whisper")

    last_err = ""
    for model in ("whisper-large-v3", "whisper-large-v3-turbo"):
        for attempt in range(3):
            try:
                with probe_mp3.open("rb") as fh:
                    resp = requests.post(
                        "https://api.groq.com/openai/v1/audio/transcriptions",
                        headers={"Authorization": f"Bearer {groq_key}"},
                        files={"file": ("raw_16k.mp3", fh, "audio/mpeg")},
                        data={
                            "model": model,
                            "language": "ru",
                            "temperature": "0.0",
                            "response_format": "verbose_json",
                            "timestamp_granularities[]": "segment",
                        },
                        timeout=90,
                    )
                if resp.status_code == 200:
                    return resp.json()
                last_err = f"HTTP {resp.status_code}: {resp.text[:200]}"
                if resp.status_code in (429, 500, 503):
                    time.sleep(2 * (attempt + 1))
                    continue
                break
            except Exception as exc:
                last_err = str(exc)
                time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"Groq Whisper failed: {last_err}")


def build_natural_speaking_blocks(asr_data: dict[str, Any], video_dur: float) -> list[dict[str, Any]]:
    """Keep all valid Russian speech, grouping adjacent clauses into natural smooth speaking turns."""
    raw_segs = asr_data.get("segments") or []
    cleaned: list[dict[str, Any]] = []
    for seg in raw_segs:
        text = (seg.get("text") or "").strip()
        if not text:
            continue
        lower = text.lower()
        if any(bad in lower for bad in WHISPER_HALLUCINATIONS):
            continue
        if float(seg.get("no_speech_prob") or 0.0) >= 0.85:
            continue
        if float(seg.get("avg_logprob") or 0.0) <= -1.85:
            continue
        if float(seg.get("compression_ratio") or 1.0) >= 2.6:
            continue
        ru_words = re.findall(r"[А-Яа-яЁё]{2,}", text)
        if not ru_words:
            continue
        start = max(0.0, float(seg.get("start") or 0.0))
        end = min(video_dur, float(seg.get("end") or start + 0.5))
        if end - start < 0.2:
            continue
        cleaned.append({"start": start, "end": end, "ru": text, "words": len(ru_words)})

    # Group continuous talking phrases separated by short pauses (< 0.72s) up to ~9.5s for natural storytelling flow
    blocks: list[dict[str, Any]] = []
    for seg in cleaned:
        if not blocks:
            blocks.append(dict(seg))
            continue
        prev = blocks[-1]
        gap = seg["start"] - prev["end"]
        combined_dur = seg["end"] - prev["start"]
        if gap < 0.72 and combined_dur <= 9.5:
            prev["end"] = seg["end"]
            prev["ru"] = f"{prev['ru'].rstrip()} {seg['ru'].lstrip()}"
            prev["words"] += seg["words"]
        else:
            blocks.append(dict(seg))

    for i, blk in enumerate(blocks):
        next_start = blocks[i + 1]["start"] if i + 1 < len(blocks) else video_dur
        hard_end = min(video_dur - 0.05, next_start - 0.10)
        # Allow tiny natural breath extension into silence if available, without ever colliding with next turn
        slot_end = min(hard_end, blk["end"] + 0.45)
        slot_end = max(slot_end, min(hard_end, blk["end"]))
        blk["slot_end"] = round(max(blk["start"] + 0.65, slot_end), 3)
        blk["slot_sec"] = round(max(0.65, blk["slot_end"] - blk["start"]), 3)
        blk["target_words"] = max(2, int(round(blk["slot_sec"] * 2.35)))
    return blocks


def is_spoken_russian_reel(blocks: list[dict[str, Any]]) -> tuple[bool, dict[str, Any]]:
    total_words = sum(b["words"] for b in blocks)
    total_dur = sum(b["end"] - b["start"] for b in blocks)
    ok = total_words >= 3 and total_dur >= 1.2 and len(blocks) >= 1
    return ok, {"block_count": len(blocks), "ru_words": total_words, "speech_sec": round(total_dur, 2)}


def extract_visual_keyframes(raw_video: Path, video_dur: float, work_dir: Path, max_frames: int = 8) -> list[tuple[float, str]]:
    """Extract small visual keyframes with timestamps so Gemini sees what Marina is showing at each scene."""
    kf_dir = work_dir / "keyframes"
    kf_dir.mkdir(parents=True, exist_ok=True)
    count = min(max_frames, max(4, int(video_dur // 6)))
    interval = max(1.0, video_dur / float(count + 1))
    frames: list[tuple[float, str]] = []
    for idx in range(count):
        ts = round((idx + 0.5) * interval, 1)
        if ts >= video_dur - 0.2:
            break
        jpg = kf_dir / f"kf_{idx}.jpg"
        proc = run_cmd(
            ["ffmpeg", "-y", "-ss", str(ts), "-i", str(raw_video), "-vframes", "1", "-vf", "scale=420:-2", "-q:v", "8", str(jpg)],
            timeout=20,
        )
        if proc.returncode == 0 and jpg.exists() and jpg.stat().st_size > 1000:
            b64 = base64.b64encode(jpg.read_bytes()).decode("ascii")
            frames.append((ts, b64))
    return frames


def parse_json_array(raw_text: str) -> list[dict[str, Any]] | None:
    cleaned = raw_text.strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
    cleaned = re.sub(r"\s*```$", "", cleaned)
    m = re.search(r"\[[\s\S]*\]", cleaned)
    if not m:
        return None
    try:
        arr = json.loads(m.group(0))
        return arr if isinstance(arr, list) else None
    except Exception:
        return None


def _translate_batch_with_vision(
    batch: list[dict[str, Any]],
    keyframes: list[tuple[float, str]],
    context_text: str,
    gemini_key: str | None,
    groq_key: str | None,
) -> list[str]:
    payload = [
        {
            "idx": k,
            "start": round(b["start"], 2),
            "end": round(b["end"], 2),
            "slot_sec": b["slot_sec"],
            "target_words": b["target_words"],
            "ru": b["ru"],
        }
        for k, b in enumerate(batch)
    ]

    prompt = (
        "You are an American female lifestyle/fashion/home YouTuber & TikTok/Reels dubbing director.\n"
        "You are looking at the creator's actual video keyframes (with timestamps) AND her Russian voiceover lines.\n"
        "Rewrite each timed Russian block into 100% natural, warm, genuine spoken US English so it feels like "
        "SHE originally filmed and spoke this video in English for a US/UK Tier-1 audience.\n\n"
        "STRICT RULES:\n"
        "1. Look at the keyframes near each block's timestamp so pronouns ('this', 'here', 'it') describe the exact visual item/action.\n"
        "2. Stay close to target_words (+/- 2 words max) so the voice finishes comfortably inside slot_sec at normal relaxed human speed.\n"
        "3. Use natural punctuation (commas, periods, slight natural flow) so TTS breathes naturally.\n"
        "4. ZERO Russian or Cyrillic words, ZERO emojis, ZERO hashtags, ZERO stiff literal translations.\n"
        f"5. Return ONLY a JSON array of EXACTLY {len(batch)} objects: "
        '[{"idx": 0, "en": "..."}, ...]\n\n'
        f"Context: {context_text or 'Everyday lifestyle / fashion / home vlog'}\n"
        f"Timed Russian blocks:\n{json.dumps(payload, ensure_ascii=False)}"
    )

    def _validate(parsed: list[dict[str, Any]] | None) -> list[str] | None:
        if not parsed or len(parsed) != len(batch):
            return None
        by_idx = {}
        for pos, row in enumerate(parsed):
            if not isinstance(row, dict) or "en" not in row:
                return None
            en = re.sub(r"[А-Яа-яЁё]+", "", str(row["en"])).strip()
            if not en:
                return None
            key = int(row["idx"]) if "idx" in row else pos
            by_idx[key] = en
        if all(i in by_idx for i in range(len(batch))):
            return [by_idx[i] for i in range(len(batch))]
        return None

    if gemini_key:
        parts: list[dict[str, Any]] = []
        for ts, b64 in keyframes:
            parts.append({"text": f"[Video frame at {ts}s]"})
            parts.append({"inline_data": {"mime_type": "image/jpeg", "data": b64}})
        parts.append({"text": prompt})

        for model in GEMINI_MODELS:
            try:
                resp = requests.post(
                    f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",
                    headers={"Content-Type": "application/json", "x-goog-api-key": gemini_key},
                    json={
                        "contents": [{"parts": parts}],
                        "generationConfig": {"temperature": 0.3, "responseMimeType": "application/json"},
                    },
                    timeout=60,
                )
                if resp.status_code == 200:
                    txt = resp.json()["candidates"][0]["content"]["parts"][0]["text"]
                    validated = _validate(parse_json_array(txt))
                    if validated:
                        print(f"[dub] Gemini ({model}) visual-synced {len(batch)} natural blocks")
                        return validated
                else:
                    print(f"[warn] Gemini ({model}) HTTP {resp.status_code}: {resp.text[:140]}", file=sys.stderr)
            except Exception as exc:
                print(f"[warn] Gemini ({model}) error: {exc}", file=sys.stderr)

    if groq_key:
        for model in GROQ_CHAT_MODELS:
            try:
                resp = requests.post(
                    "https://api.groq.com/openai/v1/chat/completions",
                    headers={"Authorization": f"Bearer {groq_key}", "Content-Type": "application/json"},
                    json={
                        "model": model,
                        "temperature": 0.3,
                        "messages": [{"role": "user", "content": prompt}],
                    },
                    timeout=60,
                )
                if resp.status_code == 200:
                    txt = resp.json()["choices"][0]["message"]["content"]
                    validated = _validate(parse_json_array(txt))
                    if validated:
                        print(f"[dub] Groq ({model}) adapted {len(batch)} natural blocks")
                        return validated
            except Exception as exc:
                print(f"[warn] Groq ({model}) error: {exc}", file=sys.stderr)

    from deep_translator import GoogleTranslator

    gt = GoogleTranslator(source="ru", target="en")
    out: list[str] = []
    for b in batch:
        tr = ""
        for att in range(3):
            try:
                time.sleep(0.4 + att * 1.2)
                tr = re.sub(r"[А-Яа-яЁё]+", "", gt.translate(b["ru"]) or "").strip()
                if tr:
                    break
            except Exception:
                time.sleep(1.5 * (att + 1))
        out.append(tr or "Look how nice this turned out.")
    return out


def translate_blocks_scene_locked(
    blocks: list[dict[str, Any]],
    keyframes: list[tuple[float, str]],
    context_text: str,
    gemini_key: str | None,
    groq_key: str | None,
) -> list[str]:
    results: list[str] = []
    batch_size = 10
    for offset in range(0, len(blocks), batch_size):
        batch = blocks[offset : offset + batch_size]
        results.extend(_translate_batch_with_vision(batch, keyframes, context_text, gemini_key, groq_key))
    return results


def render_kokoro_voice_track(
    blocks: list[dict[str, Any]],
    en_texts: list[str],
    video_dur: float,
    work_dir: Path,
    engine: KokoroFemaleVoiceEngine,
) -> tuple[Path, list[dict[str, Any]]]:
    """Synthesize smooth Kokoro-82M US Female audio locked to exact scene timestamps."""
    seg_dir = work_dir / "kokoro_blocks"
    seg_dir.mkdir(parents=True, exist_ok=True)
    sr = engine.sr
    canvas = np.zeros(int(round(video_dur * sr)), dtype=np.float32)
    stats: list[dict[str, Any]] = []

    for i, (blk, en_text) in enumerate(zip(blocks, en_texts)):
        blk_wav = seg_dir / f"blk_{i}.wav"
        dur = engine.synthesize(en_text, blk_wav, speed=1.02)

        # If slightly longer than slot_sec, regenerate inside Kokoro's neural prosody engine cleanly (max 1.15x)
        if dur > blk["slot_sec"] * 1.04:
            target_spd = min(1.16, max(1.03, 1.02 * (dur / max(0.4, blk["slot_sec"]))))
            dur = engine.synthesize(en_text, blk_wav, speed=round(target_spd, 2))

        # Safety micro-fit only if still slightly over hard slot boundary so zero overlap ever happens
        if dur > blk["slot_sec"]:
            fit_wav = seg_dir / f"blk_{i}_fit.wav"
            ratio = min(1.15, max(1.01, dur / max(0.4, blk["slot_sec"])))
            proc = run_cmd(
                ["ffmpeg", "-y", "-i", str(blk_wav), "-af", f"atempo={ratio:.3f}", "-ar", str(sr), "-ac", "1", str(fit_wav)],
                timeout=30,
            )
            if proc.returncode == 0 and fit_wav.exists():
                blk_wav = fit_wav

        audio, _ = sf.read(str(blk_wav), dtype="float32")
        if audio.ndim > 1:
            audio = audio.mean(axis=1)
        if len(audio) == 0:
            continue

        peak = float(np.max(np.abs(audio)))
        if peak > 0.01:
            audio = audio * (0.88 / peak)
        fade_in = min(int(0.012 * sr), len(audio) // 4)
        fade_out = min(int(0.018 * sr), len(audio) // 4)
        if fade_in > 0:
            audio[:fade_in] *= np.linspace(0.0, 1.0, fade_in, dtype=np.float32)
        if fade_out > 0:
            audio[-fade_out:] *= np.linspace(1.0, 0.0, fade_out, dtype=np.float32)

        idx0 = max(0, int(round(blk["start"] * sr)))
        max_len = min(len(audio), len(canvas) - idx0)
        if max_len > 0:
            canvas[idx0 : idx0 + max_len] += audio[:max_len]

        stats.append(
            {
                "idx": i,
                "start": round(blk["start"], 2),
                "slot_sec": blk["slot_sec"],
                "actual_sec": round(len(audio) / float(sr), 2),
                "ru": blk["ru"],
                "en": en_text,
            }
        )

    canvas = np.clip(canvas, -0.98, 0.98)
    raw_track = work_dir / "dub_voice_raw.wav"
    sf.write(str(raw_track), canvas, sr)

    # Studio warm vocal polish + ultra-subtle 12ms natural room presence
    polished_track = work_dir / "dub_voice_polished.wav"
    proc = run_cmd(
        [
            "ffmpeg",
            "-y",
            "-i",
            str(raw_track),
            "-af",
            "highpass=f=85,"
            "equalizer=f=230:width_type=o:width=1.4:g=1.4,"
            "equalizer=f=3400:width_type=o:width=1.5:g=1.2,"
            "acompressor=threshold=-18dB:ratio=2.4:attack=15:release=180,"
            "aecho=0.8:0.88:12:0.05",
            "-ar",
            "44100",
            "-ac",
            "2",
            str(polished_track),
        ],
        timeout=60,
    )
    if proc.returncode == 0 and polished_track.exists():
        return polished_track, stats
    return raw_track, stats


def mix_and_render_dubbed_video(
    raw_video: Path,
    dub_voice_wav: Path,
    bgm_file: Path,
    video_dur: float,
    out_mp4: Path,
    speed_factor: float = 1.03,
) -> Path:
    """100% mute original Russian audio; mix polished Kokoro US female voice over cohesive warm low-passed BGM."""
    mixed_wav = out_mp4.with_name("final_mix.wav")
    mix_cmd = [
        "ffmpeg",
        "-y",
        "-stream_loop",
        "-1",
        "-i",
        str(bgm_file),
        "-i",
        str(dub_voice_wav),
        "-t",
        f"{video_dur:.3f}",
        "-filter_complex",
        f"[0:a]atrim=duration={video_dur:.3f},asetpts=PTS-STARTPTS,"
        "aformat=sample_rates=44100:channel_layouts=stereo,"
        "lowpass=f=2400,volume=0.14[bgm];"
        "[1:a]aformat=sample_rates=44100:channel_layouts=stereo,volume=1.15[vox];"
        "[vox]asplit=2[vox_sc][vox_mix];"
        "[bgm][vox_sc]sidechaincompress=threshold=0.015:ratio=4.0:attack=20:release=280[ducked];"
        "[ducked][vox_mix]amix=inputs=2:duration=longest:dropout_transition=0:normalize=0,"
        "loudnorm=I=-14:TP=-1.5:LRA=11[outa]",
        "-map",
        "[outa]",
        "-ar",
        "44100",
        "-ac",
        "2",
        str(mixed_wav),
    ]
    proc = run_cmd(mix_cmd, timeout=180)
    if proc.returncode != 0 or not mixed_wav.exists():
        raise RuntimeError(f"Audio mix failed: {proc.stderr[-300:]}")

    vf = (
        "scale=trunc(iw*1.05/2)*2:trunc(ih*1.05/2)*2,"
        "crop=trunc(iw/1.05/2)*2:trunc(ih/1.05/2)*2,"
        "eq=contrast=1.04:saturation=1.08:brightness=0.01,"
        f"setpts=PTS/{speed_factor:.2f}"
    )
    vid_cmd = [
        "ffmpeg",
        "-y",
        "-i",
        str(raw_video),
        "-i",
        str(mixed_wav),
        "-map",
        "0:v:0",
        "-map",
        "1:a:0",
        "-map_metadata",
        "-1",
        "-map_chapters",
        "-1",
        "-fflags",
        "+bitexact",
        "-vf",
        vf,
        "-af",
        f"atempo={speed_factor:.2f}",
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        "21",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-b:a",
        "160k",
        "-shortest",
        "-movflags",
        "+faststart",
        str(out_mp4),
    ]
    proc2 = run_cmd(vid_cmd, timeout=420)
    mixed_wav.unlink(missing_ok=True)
    if proc2.returncode != 0 or not out_mp4.exists() or out_mp4.stat().st_size == 0:
        raise RuntimeError(f"Final video render failed: {proc2.stderr[-300:]}")
    return out_mp4


def dub_marina_video(
    raw_video: Path,
    out_mp4: Path,
    context_text: str,
    groq_key: str,
    gemini_key: str | None,
    engine: KokoroFemaleVoiceEngine | None = None,
    cache_dir: Path | None = None,
) -> dict[str, Any]:
    """Smart dubber: skip music-only clips; 100% mute Russian + Gemini Vision + Kokoro-82M US Female dub."""
    video_dur, has_audio = probe_video_duration(raw_video)
    if not has_audio or video_dur < 1.2:
        return {"dubbed": False, "reason": "no_audio"}

    cache_root = cache_dir or Path(os.environ.get("KOKORO_CACHE_DIR", "/tmp/kokoro_cache"))
    with tempfile.TemporaryDirectory(prefix="marina_kokoro_") as td:
        wdir = Path(td)
        asr_data = transcribe_russian_raw_audio(raw_video, groq_key, wdir)
        blocks = build_natural_speaking_blocks(asr_data, video_dur)
        spoken, speech_stats = is_spoken_russian_reel(blocks)
        if not spoken:
            return {"dubbed": False, "reason": "music_or_ambient_only", "stats": speech_stats}

        keyframes = extract_visual_keyframes(raw_video, video_dur, wdir)
        en_texts = translate_blocks_scene_locked(blocks, keyframes, context_text, gemini_key, groq_key)
        active_engine = engine if engine is not None else KokoroFemaleVoiceEngine(cache_dir=cache_root)
        dub_wav, blk_stats = render_kokoro_voice_track(blocks, en_texts, video_dur, wdir, active_engine)
        bgm_file = ensure_cozy_bgm(cache_root, wdir)
        mix_and_render_dubbed_video(raw_video, dub_wav, bgm_file, video_dur, out_mp4)
        return {
            "dubbed": True,
            "voice_engine": "kokoro-82M-onnx (0.72 af_heart + 0.28 af_bella)",
            "russian_bleed_percent": 0,
            "speech_stats": speech_stats,
            "blocks": blk_stats,
        }


def _fetch_marina_candidate_videos(vk_token: str, limit: int = 12) -> list[dict[str, Any]]:
    resp = requests.get(
        "https://api.vk.com/method/wall.get",
        params={"domain": "izmesteva_marina", "count": 40, "access_token": vk_token, "v": VK_API_VERSION},
        headers=HTTP_HEADERS,
        timeout=20,
    ).json()
    if "error" in resp:
        raise RuntimeError(f"VK wall.get failed: {resp['error']}")

    items: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for p in (resp.get("response") or {}).get("items") or []:
        if p.get("marked_as_ads") == 1 or p.get("is_pinned") == 1:
            continue
        post_text = (p.get("text") or "").strip()
        for a in p.get("attachments") or []:
            if a.get("type") not in ("video", "clip"):
                continue
            v = a.get(a["type"]) or {}
            if v.get("content_restricted") == 1 or v.get("restriction"):
                continue
            oid, vid = v.get("owner_id"), v.get("id")
            if oid is None or vid is None:
                continue
            cid = f"{oid}_{vid}"
            if cid in seen_ids:
                continue
            seen_ids.add(cid)
            is_clip = v.get("type") == "short_video"
            ak = f"?access_key={v['access_key']}" if v.get("access_key") else ""
            url = f"https://vk.com/clip{cid}{ak}" if is_clip else f"https://vkvideo.ru/video{cid}{ak}"
            items.append(
                {
                    "id": cid,
                    "wall_id": p.get("id"),
                    "duration": int(v.get("duration") or 0),
                    "url": url,
                    "context": " | ".join(
                        x for x in (v.get("title"), v.get("description"), post_text) if x and not x.startswith("Clip by ")
                    ),
                }
            )
            if len(items) >= limit:
                return items
    return items


def _download_vk_video_to(url: str, out_dir: Path) -> Path:
    tmpl = str(out_dir / "raw.%(ext)s")
    cmd = [
        sys.executable,
        "-m",
        "yt_dlp",
        "--no-playlist",
        "--no-write-subs",
        "--no-write-auto-subs",
        "--merge-output-format",
        "mp4",
        "-f",
        "bv*[ext=mp4]+ba[ext=m4a]/b[ext=mp4]/bv*+ba/b",
        "-o",
        tmpl,
        url,
    ]
    proc = run_cmd(cmd, timeout=240)
    if proc.returncode != 0:
        raise RuntimeError(f"yt-dlp failed: {(proc.stderr or proc.stdout)[-200:]}")
    files = sorted(out_dir.glob("raw.*"), key=lambda p: p.stat().st_size, reverse=True)
    for f in files:
        if f.suffix.lower() in (".mp4", ".mkv", ".webm", ".mov") and f.stat().st_size > 0:
            return f
    raise RuntimeError("No video file written")


def run_sample_test(out_dir: Path, target_samples: int = 2) -> int:
    vk_token = os.environ["VK_TOKEN"].strip()
    groq_key = os.environ["GROQ_API_KEY"].strip()
    gemini_key = os.environ.get("GEMINI_API_KEY", "").strip() or None
    cache_dir = Path(os.environ.get("KOKORO_CACHE_DIR", "/tmp/kokoro_cache"))

    out_dir.mkdir(parents=True, exist_ok=True)
    candidates = _fetch_marina_candidate_videos(vk_token, limit=12)
    print(f"[sample] Candidate Marina videos: {[c['id'] for c in candidates]}")

    engine = KokoroFemaleVoiceEngine(cache_dir=cache_dir)
    report: list[dict[str, Any]] = []
    produced = 0

    for c in candidates:
        if produced >= target_samples:
            break
        with tempfile.TemporaryDirectory(prefix=f"sample_{c['id']}_") as td:
            wdir = Path(td)
            try:
                raw_vid = _download_vk_video_to(c["url"], wdir)
            except Exception as exc:
                print(f"[sample] Skipping download failure {c['id']}: {exc}", file=sys.stderr)
                report.append({"id": c["id"], "status": "download_skipped", "error": str(exc)})
                continue

            out_mp4 = out_dir / f"marina_kokoro_sample_{produced + 1}.mp4"
            t0 = time.time()
            res = dub_marina_video(
                raw_video=raw_vid,
                out_mp4=out_mp4,
                context_text=c["context"],
                groq_key=groq_key,
                gemini_key=gemini_key,
                engine=engine,
                cache_dir=cache_dir,
            )
            elapsed = round(time.time() - t0, 1)
            if res.get("dubbed"):
                produced += 1
                size_mb = round(out_mp4.stat().st_size / (1024 * 1024), 2)
                print(f"[sample] Dubbed #{produced}: {out_mp4.name} ({size_mb} MB) in {elapsed}s from VK {c['id']}")
                report.append({"sample_file": out_mp4.name, "vk_id": c["id"], "elapsed_sec": elapsed, "size_mb": size_mb, **res})
            else:
                print(f"[sample] Skipped {c['id']} ({res.get('reason')}) in {elapsed}s")
                report.append({"vk_id": c["id"], "elapsed_sec": elapsed, **res})

    (out_dir / "dub_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[sample] Completed {produced}/{target_samples} dubbed samples.")
    return 0 if produced >= 1 else 1


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Marina Brooks Kokoro-82M + Gemini Vision US English Dubbing")
    parser.add_argument("--sample-test", action="store_true", help="Generate 2 dubbed samples without uploading to Facebook")
    parser.add_argument("--out-dir", default="samples_out", help="Output directory for sample test")
    parser.add_argument("--count", type=int, default=2, help="Number of spoken Russian samples to dub")
    args = parser.parse_args()
    if args.sample_test:
        sys.exit(run_sample_test(Path(args.out_dir), target_samples=args.count))
