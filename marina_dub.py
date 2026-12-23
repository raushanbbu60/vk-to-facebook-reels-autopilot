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
BGM_SPLITTER_MODEL = "UVR-MDX-NET-Inst_HQ_3.onnx"

HTTP_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
    ),
    "Accept-Language": "ru-RU,ru;q=0.9,en;q=0.8",
}
GEMINI_MODELS = [
    "gemini-flash-lite-latest",
    "gemini-flash-latest",
]
GROQ_CHAT_MODELS = [
    "openai/gpt-oss-120b",
    "qwen/qwen3.8-27b",
    "openai/gpt-oss-20b",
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
    _download_with_curl(KOKORO_MODEL_URL, model_path, min_bytes=200_000_000)
    _download_with_curl(KOKORO_VOICES_URL, voices_path, min_bytes=10_000_000)
    return model_path, voices_path


class KokoroFemaleVoiceEngine:
    """Natural American female Kokoro-82M voice synthesizer blended specifically for Marina's warm tone."""

    def __init__(self, cache_dir: Path | None = None):
        from kokoro_onnx import Kokoro

        self.cache_dir = cache_dir or Path(os.environ.get("KOKORO_CACHE_DIR", "/tmp/kokoro_cache"))
        model_path, voices_path = ensure_kokoro_assets(self.cache_dir)
        self.kokoro = Kokoro(str(model_path), str(voices_path))
        self.sr = 24000
        v_heart = self.kokoro.get_voice_style("af_heart")
        v_bella = self.kokoro.get_voice_style("af_bella")
        self.voice_style = (0.72 * v_heart + 0.28 * v_bella).astype(np.float32)

    def synthesize(self, text: str, out_wav: Path, speed: float = 1.0) -> float:
        clean_txt = re.sub(r"[^A-Za-z0-9\s.,!?'\"-]", " ", text or "").strip() or "Look at this."
        try:
            samples, sr = self.kokoro.create(clean_txt, voice=self.voice_style, speed=speed, lang="en-us")
        except Exception:
            samples, sr = self.kokoro.create("Check this out.", voice=self.voice_style, speed=speed, lang="en-us")
        arr = np.asarray(samples, dtype=np.float32).ravel()
        raw_wav = out_wav.with_name(out_wav.stem + "_raw.wav")
        sf.write(str(raw_wav), arr, int(sr))
        proc = run_cmd(
            [
                "ffmpeg",
                "-y",
                "-i",
                str(raw_wav),
                "-af",
                "silenceremove=start_periods=1:start_duration=0.012:start_threshold=-45dB,"
                "areverse,silenceremove=start_periods=1:start_duration=0.012:start_threshold=-45dB,areverse",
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


def transcribe_russian_with_groq(audio_path: Path, groq_key: str, work_dir: Path, tag: str = "full") -> dict[str, Any]:
    """Run Groq Whisper with word & segment timestamps."""
    probe_mp3 = work_dir / f"probe_{tag}.mp3"
    proc = run_cmd(
        ["ffmpeg", "-y", "-i", str(audio_path), "-vn", "-ar", "16000", "-ac", "1", "-b:a", "48k", str(probe_mp3)],
        timeout=60,
    )
    if proc.returncode != 0 or not probe_mp3.exists():
        raise RuntimeError(f"Failed to prepare 16k MP3 ({tag})")

    last_err = ""
    for model in ("whisper-large-v3", "whisper-large-v3-turbo"):
        for attempt in range(3):
            try:
                with probe_mp3.open("rb") as fh:
                    resp = requests.post(
                        "https://api.groq.com/openai/v1/audio/transcriptions",
                        headers={"Authorization": f"Bearer {groq_key}"},
                        files={"file": (probe_mp3.name, fh, "audio/mpeg")},
                        data=[
                            ("model", model),
                            ("language", "ru"),
                            ("temperature", "0.0"),
                            ("response_format", "verbose_json"),
                            ("timestamp_granularities[]", "word"),
                            ("timestamp_granularities[]", "segment"),
                        ],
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
    raise RuntimeError(f"Groq Whisper failed ({tag}): {last_err}")


def build_lip_tight_phrases(asr_data: dict[str, Any], video_dur: float, offset: float = 0.0) -> list[dict[str, Any]]:
    """Build tight phrase blocks anchored to exact Whisper word-level speech boundaries for lip-cadence sync."""
    words = asr_data.get("words") or []
    segments = asr_data.get("segments") or []

    # Filter hallucinated Whisper segments first to know banned time ranges
    banned_ranges: list[tuple[float, float]] = []
    valid_seg_texts: list[dict[str, Any]] = []
    for seg in segments:
        txt = (seg.get("text") or "").strip()
        lower = txt.lower()
        if any(bad in lower for bad in WHISPER_HALLUCINATIONS) or float(seg.get("no_speech_prob") or 0.0) >= 0.94:
            banned_ranges.append((float(seg.get("start") or 0.0), float(seg.get("end") or 0.0)))
            continue
        if re.search(r"[А-Яа-яЁё]{2,}", txt):
            s0 = max(0.0, float(seg.get("start") or 0.0) + offset)
            e0 = min(video_dur, float(seg.get("end") or s0 + 0.4) + offset)
            if e0 - s0 >= 0.2:
                valid_seg_texts.append({"start": s0, "end": e0, "ru": txt})

    def _is_banned(ts: float) -> bool:
        return any(a - 0.05 <= ts <= b + 0.05 for a, b in banned_ranges)

    clean_words: list[dict[str, Any]] = []
    for w in words:
        wt = (w.get("word") or "").strip()
        ws = max(0.0, float(w.get("start") or 0.0) + offset)
        we = min(video_dur, float(w.get("end") or ws + 0.2) + offset)
        if not wt or _is_banned((ws + we) / 2.0):
            continue
        clean_words.append({"word": wt, "start": ws, "end": max(ws + 0.08, we)})

    phrases: list[dict[str, Any]] = []
    if clean_words:
        cur: list[dict[str, Any]] = []
        for w in clean_words:
            if not cur:
                cur = [w]
                continue
            prev_w = cur[-1]
            gap = w["start"] - prev_w["end"]
            cur_dur = w["end"] - cur[0]["start"]
            ends_punct = prev_w["word"].endswith((".", "!", "?", ";"))
            ends_clause = prev_w["word"].endswith(",") and cur_dur >= 2.2
            if gap >= 0.28 or ends_punct or ends_clause or cur_dur >= 4.2:
                txt = " ".join(x["word"] for x in cur).strip()
                if len(re.findall(r"[А-Яа-яЁё]{2,}", txt)) >= 1:
                    phrases.append({"start": cur[0]["start"], "end": cur[-1]["end"], "ru": txt})
                cur = [w]
            else:
                cur.append(w)
        if cur:
            txt = " ".join(x["word"] for x in cur).strip()
            if len(re.findall(r"[А-Яа-яЁё]{2,}", txt)) >= 1:
                phrases.append({"start": cur[0]["start"], "end": cur[-1]["end"], "ru": txt})
    else:
        phrases = valid_seg_texts

    for p in phrases:
        p["ru_words"] = len(re.findall(r"[А-Яа-яЁё]{2,}", p["ru"]))
        p["exact_dur"] = round(max(0.45, p["end"] - p["start"]), 3)
    return phrases


def separate_creator_bgm_and_vocals(orig_wav: Path, work_dir: Path, cache_dir: Path) -> tuple[Path, Path]:
    """Use UVR-MDX-NET-Inst_HQ_3.onnx to isolate Marina's real BGM/ambience cleanly without vocal residue."""
    sep_dir = work_dir / "stems"
    sep_dir.mkdir(parents=True, exist_ok=True)
    model_dir = cache_dir / "audio_separator"
    model_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    proc = run_cmd(
        [
            "audio-separator",
            str(orig_wav),
            "--model_filename",
            BGM_SPLITTER_MODEL,
            "--output_dir",
            str(sep_dir),
            "--model_file_dir",
            str(model_dir),
            "--output_format",
            "WAV",
        ],
        timeout=300,
    )
    if proc.returncode == 0:
        wavs = list(sep_dir.glob("*.wav"))
        vocals = next((p for p in wavs if "(Vocals)" in p.name), None)
        inst = next((p for p in wavs if "(Instrumental)" in p.name), None)
        if vocals and inst and vocals.stat().st_size > 1000 and inst.stat().st_size > 1000:
            print(f"[dub] {BGM_SPLITTER_MODEL} separated creator BGM & vocals in {time.time() - t0:.1f}s")
            return vocals, inst

    print(f"[warn] {BGM_SPLITTER_MODEL} fallback: {(proc.stderr or proc.stdout)[-200:]}", file=sys.stderr)
    inst_fb = work_dir / "inst_fallback.wav"
    run_cmd(["ffmpeg", "-y", "-i", str(orig_wav), "-af", "lowpass=f=320,volume=0.35", str(inst_fb)], timeout=60)
    return orig_wav, inst_fb if inst_fb.exists() else orig_wav


def recover_missed_speech_gaps(
    vocals_wav: Path,
    phrases: list[dict[str, Any]],
    video_dur: float,
    groq_key: str,
    work_dir: Path,
) -> list[dict[str, Any]]:
    """Audit isolated vocals stem for any >1.5s gap with speech energy that initial ASR skipped."""
    vox, sr = sf.read(str(vocals_wav), dtype="float32")
    if vox.ndim > 1:
        vox = vox.mean(axis=1)

    covered = sorted((p["start"], p["end"]) for p in phrases)
    gaps: list[tuple[float, float]] = []
    cursor = 0.0
    for s, e in covered:
        if s - cursor >= 1.6:
            gaps.append((cursor, s))
        cursor = max(cursor, e)
    if video_dur - cursor >= 1.6:
        gaps.append((cursor, video_dur))

    recovered: list[dict[str, Any]] = []
    for gi, (gs, ge) in enumerate(gaps):
        i0, i1 = int(gs * sr), min(len(vox), int(ge * sr))
        seg = vox[i0:i1]
        if len(seg) < int(0.8 * sr):
            continue
        rms = float(np.sqrt(np.mean(seg**2)))
        peak = float(np.max(np.abs(seg)))
        if rms < 0.014 or peak < 0.08:
            continue

        slice_wav = work_dir / f"gap_{gi}.wav"
        sf.write(str(slice_wav), seg, sr)
        try:
            gap_asr = transcribe_russian_with_groq(slice_wav, groq_key, work_dir, tag=f"gap_{gi}")
            extra = build_lip_tight_phrases(gap_asr, video_dur, offset=gs)
            if extra:
                print(f"[dub] Recovered {len(extra)} missed spoken phrase(s) in {gs:.1f}s-{ge:.1f}s (rms={rms:.3f})")
                recovered.extend(extra)
        except Exception as exc:
            print(f"[warn] Gap ASR ({gs:.1f}-{ge:.1f}) failed: {exc}", file=sys.stderr)

    all_phrases = sorted([*phrases, *recovered], key=lambda x: (x["start"], x["end"]))
    for i, p in enumerate(all_phrases):
        next_start = all_phrases[i + 1]["start"] if i + 1 < len(all_phrases) else video_dur
        hard_end = min(video_dur - 0.04, next_start - 0.06)
        # Keep tight to exact lip end; allow max +0.20s soft landing if silence follows
        p["slot_end"] = round(max(p["start"] + 0.45, min(hard_end, p["end"] + 0.18)), 3)
        p["slot_sec"] = round(max(0.45, p["slot_end"] - p["start"]), 3)
        p["target_words"] = max(2, int(round(p["exact_dur"] * 2.4)))
    return all_phrases


def is_spoken_russian_reel(phrases: list[dict[str, Any]]) -> tuple[bool, dict[str, Any]]:
    total_words = sum(p["ru_words"] for p in phrases)
    total_dur = sum(p["end"] - p["start"] for p in phrases)
    ok = total_words >= 3 and total_dur >= 1.2 and len(phrases) >= 1
    return ok, {"phrase_count": len(phrases), "ru_words": total_words, "speech_sec": round(total_dur, 2)}


def extract_visual_keyframes(raw_video: Path, video_dur: float, work_dir: Path, max_frames: int = 8) -> list[tuple[float, str]]:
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
            frames.append((ts, base64.b64encode(jpg.read_bytes()).decode("ascii")))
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


def summarize_video_scenes(keyframes: list[tuple[float, str]], gemini_key: str | None) -> str:
    """One fast multimodal pass over keyframes to capture exact visual actions & objects per timestamp."""
    if not gemini_key or not keyframes:
        return ""
    parts: list[dict[str, Any]] = []
    for ts, b64 in keyframes[:6]:
        parts.append({"text": f"[{ts}s]"})
        parts.append({"inline_data": {"mime_type": "image/jpeg", "data": b64}})
    parts.append(
        {
            "text": (
                "Briefly list what the female creator is visibly doing or holding at each timestamp in plain English "
                "(e.g. '0-8s: holding black mini skirt and feather boa; 8-18s: pinning boa...'). Keep under 120 words."
            )
        }
    )
    for model in GEMINI_MODELS:
        try:
            resp = requests.post(
                f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",
                headers={"Content-Type": "application/json", "x-goog-api-key": gemini_key},
                json={"contents": [{"parts": parts}], "generationConfig": {"temperature": 0.2}},
                timeout=30,
            )
            if resp.status_code == 200:
                txt = resp.json()["candidates"][0]["content"]["parts"][0]["text"].strip()
                if txt:
                    print(f"[dub] Visual scene summary captured via {model}")
                    return txt
        except Exception as exc:
            print(f"[warn] Scene summary ({model}) skipped: {exc}", file=sys.stderr)
    return ""


def _translate_phrase_batch(
    batch: list[dict[str, Any]],
    full_context_lines: list[str],
    scene_summary: str,
    post_context: str,
    gemini_key: str | None,
    groq_key: str | None,
) -> list[str]:
    payload = [
        {
            "idx": k,
            "start": round(p["start"], 2),
            "end": round(p["end"], 2),
            "exact_sec": p["exact_dur"],
            "target_words": p["target_words"],
            "ru": p["ru"],
        }
        for k, p in enumerate(batch)
    ]

    prompt = (
        "You are an American female lifestyle/fashion/home creator dubbing Marina Brooks' video into native US English.\n"
        "You have the visual scene timeline, full story context, and exact phrase start/end timestamps.\n\n"
        "CRITICAL LIP & SCENE SYNC RULES:\n"
        "1. Every phrase idx N MUST match both the exact Russian meaning AND the visual object/action at start..end.\n"
        "2. Strictly match target_words (+/- 1 word) so the spoken English finishes AT THE EXACT MOMENT Marina closes her mouth at 'end'!\n"
        "3. Keep seamless conversational flow across consecutive phrases so it sounds like one natural human speaker, never robotic chunks.\n"
        "4. ZERO Russian or Cyrillic words, ZERO emojis, ZERO hashtags.\n"
        f"5. Return ONLY a valid JSON array of EXACTLY {len(batch)} items: "
        '[{"idx": 0, "en": "..."}, ...]\n\n'
        f"Post info: {post_context or 'Lifestyle / fashion / home vlog'}\n"
        f"Visual scenes: {scene_summary or 'Creator speaking on camera and demonstrating items'}\n"
        f"Full Russian story context: {' '.join(full_context_lines)[:1500]}\n"
        f"Timed phrases to adapt:\n{json.dumps(payload, ensure_ascii=False)}"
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
        for model in GEMINI_MODELS:
            for attempt in range(2):
                try:
                    resp = requests.post(
                        f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",
                        headers={"Content-Type": "application/json", "x-goog-api-key": gemini_key},
                        json={
                            "contents": [{"parts": [{"text": prompt}]}],
                            "generationConfig": {"temperature": 0.25, "responseMimeType": "application/json"},
                        },
                        timeout=30,
                    )
                    if resp.status_code == 200:
                        txt = resp.json()["candidates"][0]["content"]["parts"][0]["text"]
                        validated = _validate(parse_json_array(txt))
                        if validated:
                            print(f"[dub] Gemini ({model}) lip-synced {len(batch)} phrases")
                            return validated
                        print(f"[warn] Gemini ({model}) length mismatch for {len(batch)} phrases", file=sys.stderr)
                        break
                    print(f"[warn] Gemini ({model}) HTTP {resp.status_code}", file=sys.stderr)
                    if resp.status_code in (429, 500, 503):
                        time.sleep(1.5 * (attempt + 1))
                        continue
                    break
                except Exception as exc:
                    print(f"[warn] Gemini ({model}) error: {exc}", file=sys.stderr)
                    time.sleep(1.0)

    if groq_key:
        for model in GROQ_CHAT_MODELS:
            for attempt in range(2):
                try:
                    resp = requests.post(
                        "https://api.groq.com/openai/v1/chat/completions",
                        headers={"Authorization": f"Bearer {groq_key}", "Content-Type": "application/json"},
                        json={
                            "model": model,
                            "temperature": 0.25,
                            "messages": [{"role": "user", "content": prompt}],
                        },
                        timeout=35,
                    )
                    if resp.status_code == 200:
                        txt = resp.json()["choices"][0]["message"]["content"]
                        validated = _validate(parse_json_array(txt))
                        if validated:
                            print(f"[dub] Groq ({model}) lip-synced {len(batch)} phrases")
                            return validated
                        print(f"[warn] Groq ({model}) length mismatch ({len(batch)}): {txt[:140]}", file=sys.stderr)
                        break
                    print(f"[warn] Groq ({model}) HTTP {resp.status_code}: {resp.text[:140]}", file=sys.stderr)
                    if resp.status_code in (429, 500, 503):
                        time.sleep(1.5 * (attempt + 1))
                        continue
                    break
                except Exception as exc:
                    print(f"[warn] Groq ({model}) error: {exc}", file=sys.stderr)

    # Single-request batch fallback (no rate-limit loop)
    from deep_translator import GoogleTranslator

    gt = GoogleTranslator(source="ru", target="en")
    try:
        translated = gt.translate_batch([p["ru"] for p in batch])
        return [re.sub(r"[А-Яа-яЁё]+", "", str(t or "")).strip() or "Check this out." for t in translated]
    except Exception as exc:
        print(f"[warn] translate_batch failed: {exc}", file=sys.stderr)
        return ["Check this out." for _ in batch]


def translate_phrases_lip_synced(
    phrases: list[dict[str, Any]],
    keyframes: list[tuple[float, str]],
    post_context: str,
    gemini_key: str | None,
    groq_key: str | None,
) -> list[str]:
    scene_summary = summarize_video_scenes(keyframes, gemini_key)
    full_lines = [p["ru"] for p in phrases]
    results: list[str] = []
    batch_size = 10
    for offset in range(0, len(phrases), batch_size):
        batch = phrases[offset : offset + batch_size]
        results.extend(_translate_phrase_batch(batch, full_lines, scene_summary, post_context, gemini_key, groq_key))
    return results


def render_kokoro_lip_cadence_track(
    phrases: list[dict[str, Any]],
    en_texts: list[str],
    video_dur: float,
    work_dir: Path,
    engine: KokoroFemaleVoiceEngine,
) -> tuple[Path, list[dict[str, Any]]]:
    """Synthesize Kokoro-82M US Female speech timed tightly to Marina's exact mouth/scene start & end."""
    seg_dir = work_dir / "kokoro_phrases"
    seg_dir.mkdir(parents=True, exist_ok=True)
    sr = engine.sr
    canvas = np.zeros(int(round(video_dur * sr)), dtype=np.float32)
    stats: list[dict[str, Any]] = []

    for i, (p, en_text) in enumerate(zip(phrases, en_texts)):
        p_wav = seg_dir / f"ph_{i}.wav"
        dur = engine.synthesize(en_text, p_wav, speed=1.0)

        # Match exact Russian phrase duration cleanly using Kokoro's neural speed (natural cadence, 0.92..1.18)
        target_dur = p["exact_dur"]
        if dur > target_dur * 1.06 or dur < target_dur * 0.78:
            ratio = dur / max(0.35, target_dur)
            neural_spd = min(1.18, max(0.92, ratio))
            dur = engine.synthesize(en_text, p_wav, speed=round(neural_spd, 2))

        # Hard collision guard against next phrase start (slot_sec)
        if dur > p["slot_sec"]:
            fit_wav = seg_dir / f"ph_{i}_fit.wav"
            ratio = min(1.18, max(1.01, dur / max(0.35, p["slot_sec"])))
            proc = run_cmd(
                ["ffmpeg", "-y", "-i", str(p_wav), "-af", f"atempo={ratio:.3f}", "-ar", str(sr), "-ac", "1", str(fit_wav)],
                timeout=30,
            )
            if proc.returncode == 0 and fit_wav.exists():
                p_wav = fit_wav

        audio, _ = sf.read(str(p_wav), dtype="float32")
        if audio.ndim > 1:
            audio = audio.mean(axis=1)
        if len(audio) == 0:
            continue

        peak = float(np.max(np.abs(audio)))
        if peak > 0.01:
            audio = audio * (0.88 / peak)
        fade_in = min(int(0.010 * sr), len(audio) // 4)
        fade_out = min(int(0.015 * sr), len(audio) // 4)
        if fade_in > 0:
            audio[:fade_in] *= np.linspace(0.0, 1.0, fade_in, dtype=np.float32)
        if fade_out > 0:
            audio[-fade_out:] *= np.linspace(1.0, 0.0, fade_out, dtype=np.float32)

        idx0 = max(0, int(round(p["start"] * sr)))
        max_len = min(len(audio), len(canvas) - idx0)
        if max_len > 0:
            canvas[idx0 : idx0 + max_len] += audio[:max_len]

        stats.append(
            {
                "idx": i,
                "start": round(p["start"], 2),
                "exact_dur": p["exact_dur"],
                "actual_sec": round(len(audio) / float(sr), 2),
                "ru": p["ru"],
                "en": en_text,
            }
        )

    canvas = np.clip(canvas, -0.98, 0.98)
    raw_track = work_dir / "dub_voice_raw.wav"
    sf.write(str(raw_track), canvas, sr)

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


def mix_creator_bgm_and_render(
    raw_video: Path,
    dub_voice_wav: Path,
    inst_wav: Path,
    vocals_wav: Path,
    phrases: list[dict[str, Any]],
    video_dur: float,
    out_mp4: Path,
    speed_factor: float = 1.03,
) -> Path:
    """Keep creator's real background music/ambience with dual anti-bleed speech suppression & vocal ducking."""
    work_dir = dub_voice_wav.parent
    sr = 44100

    # Ensure 44.1kHz stereo WAVs
    inst_44 = work_dir / "inst_44.wav"
    inst_notched = work_dir / "inst_notched.wav"
    vox_44 = work_dir / "vox_44.wav"
    dub_44 = work_dir / "dub_44.wav"
    run_cmd(["ffmpeg", "-y", "-i", str(inst_wav), "-ar", str(sr), "-ac", "2", str(inst_44)], 60)
    run_cmd(
        [
            "ffmpeg",
            "-y",
            "-i",
            str(inst_44),
            "-af",
            "equalizer=f=1200:width_type=h:width=2400:g=-14",
            "-ar",
            str(sr),
            "-ac",
            "2",
            str(inst_notched),
        ],
        60,
    )
    run_cmd(["ffmpeg", "-y", "-i", str(vocals_wav), "-ar", str(sr), "-ac", "1", str(vox_44)], 60)
    run_cmd(["ffmpeg", "-y", "-i", str(dub_voice_wav), "-ar", str(sr), "-ac", "2", str(dub_44)], 60)

    inst_full, _ = sf.read(str(inst_44), dtype="float32")
    inst_clean, _ = sf.read(str(inst_notched if inst_notched.exists() else inst_44), dtype="float32")
    orig_vox, _ = sf.read(str(vox_44), dtype="float32")
    dub_arr, _ = sf.read(str(dub_44), dtype="float32")

    n_samples = int(round(video_dur * sr))

    def _fit_len(arr: np.ndarray, ch: int = 2) -> np.ndarray:
        if arr.ndim == 1 and ch == 2:
            arr = np.column_stack([arr, arr])
        elif arr.ndim > 1 and ch == 1:
            arr = arr.mean(axis=1)
        if len(arr) >= n_samples:
            return arr[:n_samples]
        pad_shape = (n_samples - len(arr), ch) if ch > 1 else (n_samples - len(arr),)
        return np.concatenate([arr, np.zeros(pad_shape, dtype=np.float32)], axis=0)

    inst_full = _fit_len(inst_full, 2)
    inst_clean = _fit_len(inst_clean, 2)
    orig_vox = _fit_len(orig_vox, 1)
    dub_arr = _fit_len(dub_arr, 2)

    # Build smooth anti-bleed speech mask: 1.0 during any spoken phrase OR any residual vocal energy
    speech_mask = np.zeros(n_samples, dtype=np.float32)
    pad_samples = int(0.14 * sr)
    for p in phrases:
        i0 = max(0, int(p["start"] * sr) - pad_samples)
        i1 = min(n_samples, int(p["slot_end"] * sr) + pad_samples)
        speech_mask[i0:i1] = 1.0

    # Also detect any residual speech frames in orig_vox (100ms windows) -> suppress speech band cleanly
    win = int(0.10 * sr)
    for i0 in range(0, n_samples, win):
        i1 = min(n_samples, i0 + win)
        if np.sqrt(np.mean(orig_vox[i0:i1] ** 2)) > 0.015:
            speech_mask[max(0, i0 - pad_samples) : min(n_samples, i1 + pad_samples)] = 1.0

    # Smooth transitions over 160ms so background swells naturally with zero abrupt jumps
    smooth_len = int(0.16 * sr)
    if smooth_len > 1:
        kernel = np.hanning(smooth_len * 2).astype(np.float32)
        kernel /= np.sum(kernel)
        speech_mask = np.convolve(speech_mask, kernel, mode="same")
    speech_mask = np.clip(speech_mask, 0.0, 1.0)[:, None]

    # Blend creator's real BGM: full real BGM during non-speaking parts (0.85), notched+ducked BGM during speech (0.18)
    bgm_active = speech_mask * (0.18 * inst_clean) + (1.0 - speech_mask) * (0.85 * inst_full)
    mixed = np.clip(bgm_active + 1.15 * dub_arr, -0.98, 0.98)

    pre_norm = work_dir / "pre_norm.wav"
    sf.write(str(pre_norm), mixed, sr)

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
        str(pre_norm),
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
        f"loudnorm=I=-14:TP=-1.5:LRA=11,atempo={speed_factor:.2f}",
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
        "-ar",
        "44100",
        "-b:a",
        "160k",
        "-shortest",
        "-movflags",
        "+faststart",
        str(out_mp4),
    ]
    proc = run_cmd(vid_cmd, timeout=420)
    if proc.returncode != 0 or not out_mp4.exists() or out_mp4.stat().st_size == 0:
        raise RuntimeError(f"Final video render failed: {proc.stderr[-300:]}")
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
    """Smart dubber: skip music-only clips; preserve creator's real BGM cleanly + tight lip-cadence Kokoro dubbing."""
    video_dur, has_audio = probe_video_duration(raw_video)
    if not has_audio or video_dur < 1.2:
        return {"dubbed": False, "reason": "no_audio"}

    cache_root = cache_dir or Path(os.environ.get("KOKORO_CACHE_DIR", "/tmp/kokoro_cache"))
    with tempfile.TemporaryDirectory(prefix="marina_sync_") as td:
        wdir = Path(td)
        asr_data = transcribe_russian_with_groq(raw_video, groq_key, wdir, tag="main")
        phrases = build_lip_tight_phrases(asr_data, video_dur)
        spoken, speech_stats = is_spoken_russian_reel(phrases)
        if not spoken:
            return {"dubbed": False, "reason": "music_or_ambient_only", "stats": speech_stats}

        orig_wav = wdir / "orig_audio.wav"
        run_cmd(["ffmpeg", "-y", "-i", str(raw_video), "-ar", "44100", "-ac", "2", str(orig_wav)], timeout=90)
        vocals_wav, inst_wav = separate_creator_bgm_and_vocals(orig_wav, wdir, cache_root)
        phrases = recover_missed_speech_gaps(vocals_wav, phrases, video_dur, groq_key, wdir)
        _, speech_stats = is_spoken_russian_reel(phrases)

        keyframes = extract_visual_keyframes(raw_video, video_dur, wdir)
        scene_summary = summarize_video_scenes(keyframes, gemini_key)
        full_lines = [p["ru"] for p in phrases]
        en_texts: list[str] = []
        for offset in range(0, len(phrases), 10):
            batch = phrases[offset : offset + 10]
            en_texts.extend(_translate_phrase_batch(batch, full_lines, scene_summary, context_text, gemini_key, groq_key))
        active_engine = engine if engine is not None else KokoroFemaleVoiceEngine(cache_dir=cache_root)
        dub_wav, ph_stats = render_kokoro_lip_cadence_track(phrases, en_texts, video_dur, wdir, active_engine)
        mix_creator_bgm_and_render(raw_video, dub_wav, inst_wav, vocals_wav, phrases, video_dur, out_mp4)
        return {
            "dubbed": True,
            "voice_engine": "kokoro-82M-onnx (0.72 af_heart + 0.28 af_bella)",
            "bgm_source": f"Creator original BGM isolated via {BGM_SPLITTER_MODEL}",
            "scene_summary": scene_summary,
            "en_script": " ".join(en_texts),
            "speech_stats": speech_stats,
            "phrases": ph_stats,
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

            out_mp4 = out_dir / f"marina_v3_sample_{produced + 1}.mp4"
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

    parser = argparse.ArgumentParser(description="Marina Brooks Tight Lip-Cadence Dubber (Creator BGM + Kokoro-82M)")
    parser.add_argument("--sample-test", action="store_true", help="Generate 2 dubbed samples without uploading to Facebook")
    parser.add_argument("--out-dir", default="samples_out", help="Output directory for sample test")
    parser.add_argument("--count", type=int, default=2, help="Number of spoken Russian samples to dub")
    args = parser.parse_args()
    if args.sample_test:
        sys.exit(run_sample_test(Path(args.out_dir), target_samples=args.count))
