import asyncio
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
OPENVOICE_V2_CFG_URL = "https://huggingface.co/myshell-ai/OpenVoiceV2/resolve/main/converter/config.json"
OPENVOICE_V2_PTH_URL = "https://huggingface.co/myshell-ai/OpenVoiceV2/resolve/main/converter/checkpoint.pth"
HTTP_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
    ),
    "Accept-Language": "ru-RU,ru;q=0.9,en;q=0.8",
}
GEMINI_MODELS = [
    "gemini-2.5-flash-lite",
    "gemini-flash-lite-latest",
    "gemini-2.5-flash",
    "gemini-flash-latest",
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


def ensure_openvoice_checkpoints(ckpt_root: Path) -> Path:
    """Download OpenVoice V2 converter checkpoints directly from Hugging Face into cloud runner cache."""
    conv_dir = ckpt_root / "checkpoints_v2" / "converter"
    converter_cfg = conv_dir / "config.json"
    converter_pth = conv_dir / "checkpoint.pth"
    if converter_cfg.exists() and converter_pth.exists() and converter_pth.stat().st_size > 100_000_000:
        return ckpt_root / "checkpoints_v2"

    conv_dir.mkdir(parents=True, exist_ok=True)
    for url, dst, min_bytes in (
        (OPENVOICE_V2_CFG_URL, converter_cfg, 200),
        (OPENVOICE_V2_PTH_URL, converter_pth, 100_000_000),
    ):
        if dst.exists() and dst.stat().st_size >= min_bytes:
            continue
        part = dst.with_suffix(dst.suffix + ".part")
        print(f"[dub] Downloading {dst.name} from Hugging Face ...")
        last_err: Exception | None = None
        for attempt in range(4):
            proc = run_cmd(
                ["curl", "-fL", "--retry", "5", "--retry-delay", "2", "-C", "-", "-o", str(part), url],
                timeout=240,
            )
            if proc.returncode == 0 and part.exists() and part.stat().st_size >= min_bytes:
                part.replace(dst)
                break
            last_err = RuntimeError(f"curl failed ({proc.returncode}): {(proc.stderr or '')[-180:]}")
            time.sleep(2 * (attempt + 1))
        if not dst.exists() or dst.stat().st_size < min_bytes:
            raise RuntimeError(f"Failed to download {dst.name}: {last_err}")
    return ckpt_root / "checkpoints_v2"


class MarinaVoiceCloner:
    """CPU-friendly OpenVoice V2 ToneColorConverter wrapper (zero watermark, pure US base + Marina timbre)."""

    def __init__(self, cache_dir: Path | None = None):
        import torch

        if not hasattr(torch.jit, "script"):
            torch.jit.script = lambda fn=None, *a, **kw: fn if fn is not None else (lambda f: f)
        from openvoice.api import OpenVoiceBaseClass, ToneColorConverter

        torch.set_num_threads(max(2, os.cpu_count() or 4))
        self.cache_dir = cache_dir or Path(os.environ.get("OPENVOICE_CACHE_DIR", "/tmp/openvoice_cache"))
        ckpt_dir = ensure_openvoice_checkpoints(self.cache_dir)
        cfg = ckpt_dir / "converter" / "config.json"
        pth = ckpt_dir / "converter" / "checkpoint.pth"

        self.device = "cpu"
        conv = ToneColorConverter.__new__(ToneColorConverter)
        OpenVoiceBaseClass.__init__(conv, str(cfg), device=self.device)
        conv.watermark_model = None
        conv.version = getattr(conv.hps, "_version_", "v1")
        self.converter = conv
        self.converter.load_ckpt(str(pth))
        self.sr = int(self.converter.hps.data.sampling_rate)

    def extract_embedding(self, wav_paths: list[Path], save_path: Path | None = None):
        valid = [str(p) for p in wav_paths if p.exists() and p.stat().st_size > 4000]
        if not valid:
            return None
        se = self.converter.extract_se(valid, se_save_path=str(save_path) if save_path else None)
        return se

    def load_embedding(self, path: Path):
        import torch

        return torch.load(str(path), map_location=torch.device(self.device))

    def convert_segment(self, src_wav: Path, src_se: Any, tgt_se: Any, out_wav: Path, tau: float = 0.35) -> Path:
        self.converter.convert(
            audio_src_path=str(src_wav),
            src_se=src_se,
            tgt_se=tgt_se,
            output_path=str(out_wav),
            tau=tau,
            message="default",
        )
        return out_wav


def separate_vocals_and_bgm(audio_wav: Path, work_dir: Path, model_cache_dir: Path) -> tuple[Path, Path, bool]:
    """Separate vocals and background/ambient stem using audio-separator ONNX on CPU."""
    sep_out = work_dir / "sep_stems"
    sep_out.mkdir(parents=True, exist_ok=True)
    model_cache_dir.mkdir(parents=True, exist_ok=True)

    cmd = [
        "audio-separator",
        str(audio_wav),
        "--model_filename",
        "Kim_Vocal_2.onnx",
        "--output_dir",
        str(sep_out),
        "--model_file_dir",
        str(model_cache_dir),
        "--output_format",
        "WAV",
    ]
    t0 = time.time()
    proc = run_cmd(cmd, timeout=300)
    if proc.returncode == 0:
        wavs = list(sep_out.glob("*.wav"))
        vocals = next((p for p in wavs if "(Vocals)" in p.name), None)
        inst = next((p for p in wavs if "(Instrumental)" in p.name), None)
        if vocals and inst and vocals.stat().st_size > 1000 and inst.stat().st_size > 1000:
            print(f"[dub] Kim_Vocal_2 separated stems cleanly in {time.time() - t0:.1f}s")
            return vocals, inst, True

    print(f"[warn] audio-separator fallback triggered: {(proc.stderr or proc.stdout)[-240:]}", file=sys.stderr)
    attenuated_bgm = work_dir / "bgm_fallback.wav"
    run_cmd(
        ["ffmpeg", "-y", "-i", str(audio_wav), "-af", "volume=0.20,lowpass=f=450", str(attenuated_bgm)],
        timeout=60,
    )
    return audio_wav, attenuated_bgm if attenuated_bgm.exists() else audio_wav, False


def transcribe_russian_with_groq(vocals_wav: Path, groq_key: str, work_dir: Path) -> dict[str, Any]:
    """Run fast Groq Whisper transcription on isolated vocals for speech detection + timestamps."""
    probe_mp3 = work_dir / "vocals_16k.mp3"
    proc = run_cmd(
        ["ffmpeg", "-y", "-i", str(vocals_wav), "-ar", "16000", "-ac", "1", "-b:a", "48k", str(probe_mp3)],
        timeout=60,
    )
    if proc.returncode != 0 or not probe_mp3.exists():
        raise RuntimeError("Failed to prepare 16k audio for Whisper")

    last_err = ""
    for model in ("whisper-large-v3", "whisper-large-v3-turbo"):
        for attempt in range(3):
            try:
                with probe_mp3.open("rb") as fh:
                    resp = requests.post(
                        "https://api.groq.com/openai/v1/audio/transcriptions",
                        headers={"Authorization": f"Bearer {groq_key}"},
                        files={"file": ("vocals_16k.mp3", fh, "audio/mpeg")},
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


def extract_valid_speech_segments(asr_data: dict[str, Any], video_dur: float) -> list[dict[str, Any]]:
    """Filter Whisper hallucinations & silence; preserve scene pauses."""
    raw_segs = asr_data.get("segments") or []
    cleaned: list[dict[str, Any]] = []
    for seg in raw_segs:
        text = (seg.get("text") or "").strip()
        if not text:
            continue
        lower = text.lower()
        if any(bad in lower for bad in WHISPER_HALLUCINATIONS):
            continue
        if float(seg.get("no_speech_prob") or 0.0) >= 0.68:
            continue
        if float(seg.get("avg_logprob") or 0.0) <= -1.35:
            continue
        if float(seg.get("compression_ratio") or 1.0) >= 2.4:
            continue
        ru_words = re.findall(r"[А-Яа-яЁё]{2,}", text)
        if not ru_words:
            continue
        start = max(0.0, float(seg.get("start") or 0.0))
        end = min(video_dur, float(seg.get("end") or start + 0.5))
        if end - start < 0.25:
            continue
        cleaned.append({"start": start, "end": end, "ru": text, "words": len(ru_words)})

    # Merge only micro-pauses inside the same incomplete sentence
    merged: list[dict[str, Any]] = []
    for seg in cleaned:
        if not merged:
            merged.append(dict(seg))
            continue
        prev = merged[-1]
        gap = seg["start"] - prev["end"]
        ends_sentence = prev["ru"].rstrip().endswith((".", "!", "?"))
        if gap < 0.22 and not ends_sentence and (seg["end"] - prev["start"]) <= 5.8:
            prev["end"] = seg["end"]
            prev["ru"] = f"{prev['ru'].rstrip()} {seg['ru'].lstrip()}"
            prev["words"] += seg["words"]
        else:
            merged.append(dict(seg))

    for i, seg in enumerate(merged):
        next_start = merged[i + 1]["start"] if i + 1 < len(merged) else video_dur
        hard_end = min(video_dur - 0.05, next_start - 0.08)
        slot_end = min(hard_end, seg["end"] + 0.32)
        slot_end = max(slot_end, min(hard_end, seg["end"]))
        seg["slot_end"] = round(max(seg["start"] + 0.55, slot_end), 3)
        seg["slot_sec"] = round(max(0.55, seg["slot_end"] - seg["start"]), 3)
        seg["max_words"] = max(2, int(round(seg["slot_sec"] * 2.4)))
    return merged


def is_spoken_russian_reel(segments: list[dict[str, Any]]) -> tuple[bool, dict[str, Any]]:
    total_words = sum(s["words"] for s in segments)
    total_dur = sum(s["end"] - s["start"] for s in segments)
    ok = total_words >= 3 and total_dur >= 1.2 and len(segments) >= 1
    return ok, {"segment_count": len(segments), "ru_words": total_words, "speech_sec": round(total_dur, 2)}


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


def _translate_batch_scene_locked(
    batch: list[dict[str, Any]],
    context_text: str,
    gemini_key: str | None,
    groq_key: str | None,
) -> list[str]:
    items_payload = [
        {
            "idx": k,
            "start": round(s["start"], 2),
            "end": round(s["end"], 2),
            "slot_sec": s["slot_sec"],
            "max_words": s["max_words"],
            "ru": s["ru"],
        }
        for k, s in enumerate(batch)
    ]

    prompt = (
        "You are an expert American English lifestyle & cooking voiceover dubbing adapter.\n"
        "Translate each timed Russian speech segment into natural, warm, conversational US English "
        "for a female home/countryside lifestyle creator talking directly to a Tier-1 US/UK audience.\n\n"
        "CRITICAL RULES:\n"
        "1. Keep exact 1-to-1 alignment: item idx N MUST match what she says/shows in that exact scene.\n"
        "2. Respect max_words strictly so the spoken English fits inside slot_sec without rushing.\n"
        "3. Use idiomatic spoken US English (e.g. 'I'm tossing in...', 'Look how creamy this gets'), "
        "never stiff word-for-word translation.\n"
        "4. NO Russian/Cyrillic letters, NO emojis, NO hashtags, NO quotation marks unless spoken.\n"
        f"5. Return ONLY a JSON array of EXACTLY {len(batch)} objects: "
        '[{"idx": 0, "en": "..."}, ...]\n\n'
        f"Post context (if any): {context_text or 'Everyday home/cooking lifestyle reel'}\n"
        f"Segments:\n{json.dumps(items_payload, ensure_ascii=False)}"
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
            try:
                resp = requests.post(
                    f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",
                    headers={"Content-Type": "application/json", "x-goog-api-key": gemini_key},
                    json={
                        "contents": [{"parts": [{"text": prompt}]}],
                        "generationConfig": {"temperature": 0.25, "responseMimeType": "application/json"},
                    },
                    timeout=60,
                )
                if resp.status_code == 200:
                    txt = resp.json()["candidates"][0]["content"]["parts"][0]["text"]
                    validated = _validate(parse_json_array(txt))
                    if validated:
                        return validated
                    print(f"[warn] Gemini dub ({model}) batch length mismatch ({len(batch)})", file=sys.stderr)
                else:
                    print(f"[warn] Gemini dub ({model}) HTTP {resp.status_code}", file=sys.stderr)
            except Exception as exc:
                print(f"[warn] Gemini dub translate ({model}) error: {exc}", file=sys.stderr)

    if groq_key:
        for model in GROQ_CHAT_MODELS:
            try:
                resp = requests.post(
                    "https://api.groq.com/openai/v1/chat/completions",
                    headers={"Authorization": f"Bearer {groq_key}", "Content-Type": "application/json"},
                    json={
                        "model": model,
                        "temperature": 0.25,
                        "messages": [{"role": "user", "content": prompt}],
                    },
                    timeout=60,
                )
                if resp.status_code == 200:
                    txt = resp.json()["choices"][0]["message"]["content"]
                    validated = _validate(parse_json_array(txt))
                    if validated:
                        return validated
                    print(f"[warn] Groq dub ({model}) batch length mismatch ({len(batch)})", file=sys.stderr)
                else:
                    print(f"[warn] Groq dub ({model}) HTTP {resp.status_code}: {resp.text[:140]}", file=sys.stderr)
            except Exception as exc:
                print(f"[warn] Groq dub translate ({model}) error: {exc}", file=sys.stderr)

    # Fallback: polite chunked GoogleTranslator with rate-limit guard
    from deep_translator import GoogleTranslator

    gt = GoogleTranslator(source="ru", target="en")
    out: list[str] = []
    for s in batch:
        tr_text = ""
        for att in range(3):
            try:
                time.sleep(0.35 + att * 1.2)
                tr_text = re.sub(r"[А-Яа-яЁё]+", "", gt.translate(s["ru"]) or "").strip()
                if tr_text:
                    break
            except Exception as exc:
                print(f"[warn] GoogleTranslator retry ({att + 1}/3): {exc}", file=sys.stderr)
                time.sleep(1.5 * (att + 1))
        out.append(tr_text or "Look how lovely this turns out.")
    return out


def translate_segments_scene_locked(
    segments: list[dict[str, Any]],
    context_text: str,
    gemini_key: str | None,
    groq_key: str | None,
) -> list[str]:
    """Translate Russian segments in safe 12-item batches into natural Tier-1 US English."""
    results: list[str] = []
    batch_size = 12
    for offset in range(0, len(segments), batch_size):
        batch = segments[offset : offset + batch_size]
        results.extend(_translate_batch_scene_locked(batch, context_text, gemini_key, groq_key))
    return results


async def _edge_tts_to_file(text: str, voice: str, rate: str, out_mp3: Path) -> None:
    import edge_tts

    comm = edge_tts.Communicate(text=text, voice=voice, rate=rate)
    await comm.save(str(out_mp3))


def synth_edge_tts_wav(text: str, out_wav: Path, target_sr: int, voice: str, rate: str = "+0%") -> Path:
    mp3_path = out_wav.with_suffix(".mp3")
    last_err: Exception | None = None
    for attempt in range(3):
        try:
            asyncio.run(_edge_tts_to_file(text, voice, rate, mp3_path))
            proc = run_cmd(
                [
                    "ffmpeg",
                    "-y",
                    "-i",
                    str(mp3_path),
                    "-af",
                    "silenceremove=start_periods=1:start_duration=0.02:start_threshold=-42dB,"
                    "areverse,silenceremove=start_periods=1:start_duration=0.02:start_threshold=-42dB,areverse",
                    "-ar",
                    str(target_sr),
                    "-ac",
                    "1",
                    str(out_wav),
                ],
                timeout=30,
            )
            if proc.returncode == 0 and out_wav.exists() and out_wav.stat().st_size > 1000:
                mp3_path.unlink(missing_ok=True)
                return out_wav
        except Exception as exc:
            last_err = exc
            time.sleep(1.0 * (attempt + 1))
    raise RuntimeError(f"edge-tts failed for '{text[:40]}': {last_err}")


def slice_clean_vocal_clips(
    vocals_wav: Path,
    segments: list[dict[str, Any]],
    out_dir: Path,
    target_sr: int,
    max_total_sec: float = 28.0,
) -> list[Path]:
    """Extract clean spoken segments from isolated vocals to capture Marina's vocal timbre."""
    data, sr = sf.read(str(vocals_wav), dtype="float32")
    if data.ndim > 1:
        data = data.mean(axis=1)
    clips: list[Path] = []
    acc_sec = 0.0
    for idx, seg in enumerate(segments):
        if acc_sec >= max_total_sec:
            break
        dur = seg["end"] - seg["start"]
        if dur < 1.1:
            continue
        i0 = max(0, int(seg["start"] * sr))
        i1 = min(len(data), int(seg["end"] * sr))
        chunk = data[i0:i1]
        rms = float(np.sqrt(np.mean(chunk**2))) if len(chunk) else 0.0
        if rms < 0.008:
            continue
        clip_raw = out_dir / f"ref_raw_{idx}.wav"
        clip_rs = out_dir / f"ref_{idx}.wav"
        sf.write(str(clip_raw), chunk, sr)
        proc = run_cmd(["ffmpeg", "-y", "-i", str(clip_raw), "-ar", str(target_sr), "-ac", "1", str(clip_rs)], 20)
        if proc.returncode == 0 and clip_rs.exists():
            clips.append(clip_rs)
            acc_sec += dur
    return clips


def fit_audio_to_slot(wav_path: Path, slot_sec: float, target_sr: int, out_wav: Path) -> Path:
    data, sr = sf.read(str(wav_path), dtype="float32")
    if data.ndim > 1:
        data = data.mean(axis=1)
    cur_dur = len(data) / float(sr)
    if cur_dur <= slot_sec:
        sf.write(str(out_wav), data, sr)
        return out_wav

    ratio = min(1.22, max(1.01, cur_dur / max(0.3, slot_sec)))
    proc = run_cmd(
        [
            "ffmpeg",
            "-y",
            "-i",
            str(wav_path),
            "-af",
            f"atempo={ratio:.3f}",
            "-ar",
            str(target_sr),
            "-ac",
            "1",
            str(out_wav),
        ],
        timeout=30,
    )
    if proc.returncode == 0 and out_wav.exists():
        return out_wav
    sf.write(str(out_wav), data, sr)
    return out_wav


def render_dubbed_track(
    segments: list[dict[str, Any]],
    en_texts: list[str],
    vocals_wav: Path,
    video_dur: float,
    work_dir: Path,
    cloner: MarinaVoiceCloner | None,
    master_se_path: Path | None,
    base_voice: str = "en-US-JennyNeural",
) -> tuple[Path, dict[str, Any]]:
    """Synthesize pure US English per segment, clone into Marina's vocal timbre, and assemble timeline."""
    target_sr = cloner.sr if cloner else 24000
    seg_dir = work_dir / "tts_segs"
    seg_dir.mkdir(parents=True, exist_ok=True)

    tgt_se = None
    src_se = None
    used_cloning = False

    if cloner is not None:
        ref_dir = work_dir / "ref_clips"
        ref_dir.mkdir(parents=True, exist_ok=True)
        clip_refs = slice_clean_vocal_clips(vocals_wav, segments, ref_dir, target_sr)
        clip_se = cloner.extract_embedding(clip_refs) if clip_refs else None

        master_se = None
        if master_se_path and master_se_path.exists():
            master_se = cloner.load_embedding(master_se_path)
        elif clip_se is not None and master_se_path:
            master_se_path.parent.mkdir(parents=True, exist_ok=True)
            import torch

            torch.save(clip_se.cpu(), str(master_se_path))
            master_se = clip_se

        if master_se is not None and clip_se is not None:
            tgt_se = 0.72 * master_se + 0.28 * clip_se
        elif master_se is not None:
            tgt_se = master_se
        else:
            tgt_se = clip_se

        # Extract base Edge-TTS speaker embedding once from a clean calibration utterance
        calib_wav = seg_dir / "base_calib.wav"
        synth_edge_tts_wav(
            "Today I am making one of my favorite cozy homemade recipes from scratch right in my kitchen.",
            calib_wav,
            target_sr,
            base_voice,
        )
        src_se = cloner.extract_embedding([calib_wav])
        used_cloning = tgt_se is not None and src_se is not None

    canvas = np.zeros(int(round(video_dur * target_sr)), dtype=np.float32)
    per_seg_stats: list[dict[str, Any]] = []

    for i, (seg, en_text) in enumerate(zip(segments, en_texts)):
        base_wav = seg_dir / f"seg_{i}_base.wav"
        synth_edge_tts_wav(en_text, base_wav, target_sr, base_voice, rate="+0%")
        base_data, _ = sf.read(str(base_wav), dtype="float32")
        base_dur = len(base_data) / float(target_sr)

        if base_dur > seg["slot_sec"] * 1.12:
            rate_pct = min(28, max(8, int(round(((base_dur / seg["slot_sec"]) - 1.0) * 100))))
            synth_edge_tts_wav(en_text, base_wav, target_sr, base_voice, rate=f"+{rate_pct}%")

        if used_cloning and cloner is not None:
            cloned_wav = seg_dir / f"seg_{i}_cloned.wav"
            cloner.convert_segment(base_wav, src_se=src_se, tgt_se=tgt_se, out_wav=cloned_wav, tau=0.35)
            # Re-trim tiny leading/trailing tail after conversion
            trimmed_wav = seg_dir / f"seg_{i}_trimmed.wav"
            run_cmd(
                [
                    "ffmpeg",
                    "-y",
                    "-i",
                    str(cloned_wav),
                    "-af",
                    "silenceremove=start_periods=1:start_duration=0.015:start_threshold=-40dB,"
                    "areverse,silenceremove=start_periods=1:start_duration=0.015:start_threshold=-40dB,areverse",
                    "-ar",
                    str(target_sr),
                    "-ac",
                    "1",
                    str(trimmed_wav),
                ],
                20,
            )
            src_for_fit = trimmed_wav if trimmed_wav.exists() and trimmed_wav.stat().st_size > 1000 else cloned_wav
        else:
            src_for_fit = base_wav

        fitted_wav = seg_dir / f"seg_{i}_fit.wav"
        fit_audio_to_slot(src_for_fit, seg["slot_sec"], target_sr, fitted_wav)

        seg_audio, _ = sf.read(str(fitted_wav), dtype="float32")
        if seg_audio.ndim > 1:
            seg_audio = seg_audio.mean(axis=1)
        if len(seg_audio) == 0:
            continue

        # Peak-normalize each line gently & fade edges so zero clicks
        peak = float(np.max(np.abs(seg_audio)))
        if peak > 0.01:
            seg_audio = seg_audio * (0.85 / peak)
        fade_in = min(int(0.012 * target_sr), len(seg_audio) // 4)
        fade_out = min(int(0.015 * target_sr), len(seg_audio) // 4)
        if fade_in > 0:
            seg_audio[:fade_in] *= np.linspace(0.0, 1.0, fade_in, dtype=np.float32)
        if fade_out > 0:
            seg_audio[-fade_out:] *= np.linspace(1.0, 0.0, fade_out, dtype=np.float32)

        idx0 = max(0, int(round(seg["start"] * target_sr)))
        max_len = min(len(seg_audio), len(canvas) - idx0)
        if max_len > 0:
            canvas[idx0 : idx0 + max_len] += seg_audio[:max_len]

        per_seg_stats.append(
            {
                "idx": i,
                "start": round(seg["start"], 2),
                "slot_sec": seg["slot_sec"],
                "actual_sec": round(len(seg_audio) / float(target_sr), 2),
                "ru": seg["ru"],
                "en": en_text,
            }
        )

    canvas = np.clip(canvas, -0.98, 0.98)
    dub_wav = work_dir / "dub_voice_track.wav"
    sf.write(str(dub_wav), canvas, target_sr)
    return dub_wav, {"used_cloning": used_cloning, "segments": per_seg_stats}


def mix_and_render_final_video(
    raw_video: Path,
    dub_voice_wav: Path,
    bgm_wav: Path,
    out_mp4: Path,
    speed_factor: float = 1.03,
) -> Path:
    """Sidechain-duck original BGM/kitchen sounds under dubbed Marina English voice, apply light visual edit, strip all metadata."""
    mixed_wav = out_mp4.with_name("mixed_audio.wav")
    mix_cmd = [
        "ffmpeg",
        "-y",
        "-i",
        str(bgm_wav),
        "-i",
        str(dub_voice_wav),
        "-filter_complex",
        "[0:a]aformat=sample_rates=44100:channel_layouts=stereo,volume=0.82[bgm];"
        "[1:a]aformat=sample_rates=44100:channel_layouts=stereo,volume=1.18[vox];"
        "[vox]asplit=2[vox_sc][vox_mix];"
        "[bgm][vox_sc]sidechaincompress=threshold=0.02:ratio=4.5:attack=15:release=220[ducked];"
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
        raise RuntimeError(f"Final dubbed video render failed: {proc2.stderr[-300:]}")
    return out_mp4


def dub_marina_video(
    raw_video: Path,
    out_mp4: Path,
    context_text: str,
    groq_key: str,
    gemini_key: str | None,
    cloner: MarinaVoiceCloner | None = None,
    cache_dir: Path | None = None,
    master_se_path: Path | None = None,
) -> dict[str, Any]:
    """Full smart dubbing router: skip music-only clips; clone & scene-sync spoken Russian clips."""
    video_dur, has_audio = probe_video_duration(raw_video)
    if not has_audio or video_dur < 1.2:
        return {"dubbed": False, "reason": "no_audio"}

    cache_root = cache_dir or Path(os.environ.get("OPENVOICE_CACHE_DIR", "/tmp/openvoice_cache"))
    with tempfile.TemporaryDirectory(prefix="marina_dub_") as td:
        wdir = Path(td)
        orig_wav = wdir / "orig_audio.wav"
        proc = run_cmd(["ffmpeg", "-y", "-i", str(raw_video), "-ar", "44100", "-ac", "2", str(orig_wav)], timeout=90)
        if proc.returncode != 0 or not orig_wav.exists():
            return {"dubbed": False, "reason": "audio_extract_failed"}

        vocals_wav, bgm_wav, clean_stems = separate_vocals_and_bgm(
            orig_wav, wdir, cache_root / "audio_separator"
        )
        asr_data = transcribe_russian_with_groq(vocals_wav, groq_key, wdir)
        segments = extract_valid_speech_segments(asr_data, video_dur)
        spoken, speech_stats = is_spoken_russian_reel(segments)
        if not spoken:
            return {"dubbed": False, "reason": "music_or_ambient_only", "stats": speech_stats}

        en_texts = translate_segments_scene_locked(segments, context_text, gemini_key, groq_key)
        active_cloner = cloner if cloner is not None else MarinaVoiceCloner(cache_dir=cache_root)
        dub_wav, render_meta = render_dubbed_track(
            segments=segments,
            en_texts=en_texts,
            vocals_wav=vocals_wav,
            video_dur=video_dur,
            work_dir=wdir,
            cloner=active_cloner,
            master_se_path=master_se_path,
        )
        mix_and_render_final_video(raw_video, dub_wav, bgm_wav, out_mp4)
        return {
            "dubbed": True,
            "clean_stems": clean_stems,
            "speech_stats": speech_stats,
            **render_meta,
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
                    "context": " | ".join(x for x in (v.get("title"), v.get("description"), post_text) if x and not x.startswith("Clip by ")),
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
    cache_dir = Path(os.environ.get("OPENVOICE_CACHE_DIR", "/tmp/openvoice_cache"))
    master_se_path = cache_dir / "marina_se.pth"

    out_dir.mkdir(parents=True, exist_ok=True)
    candidates = _fetch_marina_candidate_videos(vk_token, limit=12)
    print(f"[sample] Found {len(candidates)} candidate non-ad Marina videos: {[c['id'] for c in candidates]}")

    cloner = MarinaVoiceCloner(cache_dir=cache_dir)
    # Build Marina's master vocal embedding first from up to 2 spoken clips if not cached
    if not master_se_path.exists():
        ref_pool_clips: list[Path] = []
        with tempfile.TemporaryDirectory(prefix="marina_master_ref_") as rtmp:
            rdir = Path(rtmp)
            for c in candidates:
                if len(ref_pool_clips) >= 6:
                    break
                cdir = rdir / c["id"]
                cdir.mkdir(parents=True, exist_ok=True)
                try:
                    rv = _download_vk_video_to(c["url"], cdir)
                    dur, has_aud = probe_video_duration(rv)
                    if not has_aud or dur < 4:
                        continue
                    owav = cdir / "orig.wav"
                    run_cmd(["ffmpeg", "-y", "-i", str(rv), "-ar", "44100", "-ac", "2", str(owav)], 60)
                    v_wav, _, _ = separate_vocals_and_bgm(owav, cdir, cache_dir / "audio_separator")
                    asr = transcribe_russian_with_groq(v_wav, groq_key, cdir)
                    segs = extract_valid_speech_segments(asr, dur)
                    spoken, _ = is_spoken_russian_reel(segs)
                    if spoken:
                        clips = slice_clean_vocal_clips(v_wav, segs, cdir, cloner.sr, max_total_sec=20.0)
                        ref_pool_clips.extend(clips)
                except Exception as exc:
                    print(f"[sample] Master ref scan skip {c['id']}: {exc}", file=sys.stderr)
            if ref_pool_clips:
                cloner.extract_embedding(ref_pool_clips[:8], save_path=master_se_path)
                print(f"[sample] Saved Marina master speaker embedding from {len(ref_pool_clips[:8])} clean vocal clips")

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

            out_mp4 = out_dir / f"marina_dub_sample_{produced + 1}.mp4"
            t0 = time.time()
            res = dub_marina_video(
                raw_video=raw_vid,
                out_mp4=out_mp4,
                context_text=c["context"],
                groq_key=groq_key,
                gemini_key=gemini_key,
                cloner=cloner,
                cache_dir=cache_dir,
                master_se_path=master_se_path,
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

    parser = argparse.ArgumentParser(description="Marina Brooks Russian->English Voice Cloned Dubbing")
    parser.add_argument("--sample-test", action="store_true", help="Generate dubbed samples without uploading to Facebook")
    parser.add_argument("--out-dir", default="samples_out", help="Output directory for sample test")
    parser.add_argument("--count", type=int, default=2, help="Number of spoken Russian samples to dub")
    args = parser.parse_args()
    if args.sample_test:
        sys.exit(run_sample_test(Path(args.out_dir), target_samples=args.count))
