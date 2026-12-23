import json
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import requests

VK_API_VERSION = "5.199"
FB_GRAPH_VERSION = "v25.0"
MAX_IDS_PER_ROUTE = 300

GEMINI_MODELS = [
    "gemini-flash-lite-latest",
    "gemini-flash-latest",
    "gemini-2.5-flash",
]
GROQ_CHAT_MODELS = [
    "openai/gpt-oss-120b",
    "qwen/qwen3.8-27b",
    "openai/gpt-oss-20b",
]
MARINA_DUB_ROUTES = {"izmesteva_marina"}

HTTP_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
    ),
    "Accept-Language": "ru-RU,ru;q=0.9,en;q=0.8",
}


def redact_secrets(text: str, secrets: list[str]) -> str:
    result = text
    for secret in secrets:
        if secret and len(secret) >= 6:
            result = result.replace(secret, "[REDACTED]")
    return result


def collect_secrets(routes: list[dict[str, Any]], extra: list[str | None]) -> list[str]:
    secrets: list[str] = []
    for item in extra:
        if item:
            secrets.append(item)
    for route in routes:
        for key in ("fb_page_token", "vk_token"):
            val = route.get(key)
            if isinstance(val, str) and val.strip():
                secrets.append(val.strip())
    return secrets


def extract_vk_identifier(target: str) -> str:
    target = (target or "").strip().rstrip("/")
    if re.fullmatch(r"-?\d+", target):
        return target
    m = re.match(r"^(?:https?://)?(?:(?:m|new)\.)?(?:vk\.com|vkvideo\.ru)/(.+)$", target)
    path = m.group(1) if m else target
    path = path.split("?")[0].split("#")[0].strip("/")
    if path.startswith("video/@"):
        path = path[len("video/@") :]
    elif path.startswith("clips/"):
        path = path[len("clips/") :]
    elif path.startswith("@"):
        path = path[1:]
    if "/" in path:
        path = path.split("/")[0]
    return path.lstrip("@")


def vk_api_call(method: str, vk_token: str, secrets: list[str], **params: Any) -> dict[str, Any]:
    payload = {**params, "access_token": vk_token, "v": VK_API_VERSION}
    last_err: Exception | None = None
    for attempt in range(3):
        try:
            resp = requests.get(
                f"https://api.vk.com/method/{method}",
                params=payload,
                headers=HTTP_HEADERS,
                timeout=20,
            )
            resp.raise_for_status()
            data = resp.json()
            if "error" in data:
                err = data["error"]
                raise RuntimeError(f"VK API {method} error {err.get('error_code')}: {err.get('error_msg')}")
            return data.get("response", {})
        except Exception as exc:
            last_err = exc
            if attempt < 2:
                time.sleep(1.5 * (2**attempt))
    raise RuntimeError(redact_secrets(str(last_err), secrets))


def resolve_vk_owner_id(route: dict[str, Any], vk_token: str, secrets: list[str]) -> str:
    raw_oid = route.get("vk_owner_id")
    if raw_oid is not None and str(raw_oid).strip():
        return str(raw_oid).strip()

    ident = extract_vk_identifier(route.get("vk_target") or route.get("name") or "")
    if re.fullmatch(r"-\d+", ident):
        return ident
    m = re.fullmatch(r"(?:club|public)(\d+)", ident)
    if m:
        return f"-{m.group(1)}"

    try:
        resp = vk_api_call("groups.getById", vk_token, secrets, group_id=ident)
        groups = resp.get("groups") if isinstance(resp, dict) else resp
        if groups:
            return f"-{groups[0]['id']}"
    except Exception:
        pass

    resolved = vk_api_call("utils.resolveScreenName", vk_token, secrets, screen_name=ident)
    if not resolved or "object_id" not in resolved:
        raise RuntimeError(f"Could not resolve VK target: {ident}")
    obj_type = resolved.get("type")
    obj_id = resolved["object_id"]
    return f"-{obj_id}" if obj_type in ("group", "page", "event") else str(obj_id)


def best_photo_url(photo: dict[str, Any]) -> str | None:
    sizes = photo.get("sizes") or []
    if sizes:
        best = max(sizes, key=lambda s: int(s.get("width") or 0) * int(s.get("height") or 0))
        if best.get("url"):
            return str(best["url"])
    orig = (photo.get("orig_photo") or {}).get("url")
    return str(orig) if orig else None


def is_restricted_video(vid: dict[str, Any]) -> bool:
    if not isinstance(vid, dict):
        return True
    if vid.get("content_restricted") == 1 or vid.get("restriction"):
        return True
    if str(vid.get("title") or "").strip().lower() == "access restricted":
        return True
    return False


def build_video_item(vid: dict[str, Any], post_text: str = "", post_date: int | None = None) -> dict[str, Any] | None:
    if is_restricted_video(vid):
        return None
    owner_id = vid.get("owner_id")
    video_id = vid.get("id")
    if owner_id is None or video_id is None:
        return None
    canonical_id = f"{owner_id}_{video_id}"
    is_clip = vid.get("type") == "short_video"
    url = f"https://vk.com/clip{canonical_id}" if is_clip else f"https://vkvideo.ru/video{canonical_id}"
    title = (vid.get("title") or "").strip()
    desc = (vid.get("description") or "").strip() or post_text.strip()
    return {
        "id": canonical_id,
        "kind": "video",
        "is_clip": is_clip,
        "item_num": int(video_id),
        "title": title,
        "description": desc,
        "date": int(vid.get("date") or post_date or 0),
        "duration": int(vid.get("duration") or 0),
        "url": url,
        "access_key": vid.get("access_key"),
    }


def fetch_route_items(route: dict[str, Any], vk_token: str, secrets: list[str]) -> list[dict[str, Any]]:
    oid = resolve_vk_owner_id(route, vk_token, secrets)
    by_id: dict[str, dict[str, Any]] = {}

    wall = vk_api_call("wall.get", vk_token, secrets, owner_id=oid, count=30)
    for post in wall.get("items", []):
        if post.get("marked_as_ads") == 1 or post.get("is_pinned") == 1:
            continue
        post_id = post.get("id")
        post_text = (post.get("text") or "").strip()
        post_date = int(post.get("date") or 0)
        attachments = post.get("attachments") or []

        found_video = False
        photo_urls: list[str] = []
        for att in attachments:
            atype = att.get("type")
            if atype in ("video", "clip") and isinstance(att.get(atype), dict):
                rec = build_video_item(att[atype], post_text, post_date)
                if rec and rec["id"] not in by_id:
                    by_id[rec["id"]] = rec
                found_video = True
            elif atype == "photo" and isinstance(att.get("photo"), dict):
                purl = best_photo_url(att["photo"])
                if purl:
                    photo_urls.append(purl)

        if not found_video and photo_urls and post_id is not None:
            pid = f"wall_{oid}_{post_id}"
            by_id[pid] = {
                "id": pid,
                "kind": "photo",
                "is_clip": False,
                "item_num": int(post_id),
                "title": "",
                "description": post_text,
                "date": post_date,
                "duration": 0,
                "photo_urls": photo_urls,
                "url": f"https://vk.com/wall{oid}_{post_id}",
            }

    try:
        vids = vk_api_call("video.get", vk_token, secrets, owner_id=oid, count=20)
        for item in vids.get("items", []):
            rec = build_video_item(item)
            if rec and rec["id"] not in by_id:
                by_id[rec["id"]] = rec
    except Exception as exc:
        print(f"[warn] [{route['name']}] video.get skipped: {redact_secrets(str(exc), secrets)}", file=sys.stderr)

    items = list(by_id.values())
    items.sort(key=lambda x: (x["date"], x["item_num"]))
    return items


def enrich_video_text(item: dict[str, Any], vk_token: str, secrets: list[str]) -> None:
    if item["kind"] != "video":
        return
    if item["description"] and item["title"] and not item["title"].startswith("Clip by "):
        return
    try:
        vid_ref = item["id"]
        if item.get("access_key"):
            vid_ref = f"{vid_ref}_{item['access_key']}"
        resp = vk_api_call("video.get", vk_token, secrets, videos=vid_ref)
        entries = resp.get("items") or []
        if entries:
            v = entries[0]
            if is_restricted_video(v):
                item["restricted"] = True
                return
            if v.get("description") and not item["description"]:
                item["description"] = v["description"].strip()
            if v.get("title") and (not item["title"] or item["title"].startswith("Clip by ")):
                item["title"] = v["title"].strip()
            if v.get("duration") and not item["duration"]:
                item["duration"] = int(v["duration"])
    except Exception:
        pass


def candidate_urls(item: dict[str, Any]) -> list[str]:
    vid = item["id"]
    ak = f"?access_key={item['access_key']}" if item.get("access_key") else ""
    if item.get("is_clip"):
        urls = [
            f"https://vk.com/clip{vid}{ak}",
            f"https://vkvideo.ru/video{vid}{ak}",
            f"https://vkvideo.ru/clip{vid}{ak}",
            f"https://vk.com/video{vid}{ak}",
        ]
    else:
        urls = [
            f"https://vkvideo.ru/video{vid}{ak}",
            f"https://vk.com/video{vid}{ak}",
        ]
    if item.get("url") and item["url"] not in urls:
        urls.insert(0, item["url"])
    return urls


def download_direct_vk_mp4_fallback(url: str, work_dir: Path) -> Path | None:
    """Fallback downloader if yt-dlp hits the VK subtitle NoneType.split bug."""
    try:
        resp = requests.get(url, headers=HTTP_HEADERS, timeout=20)
        resp.raise_for_status()
        m = re.search(r"var\s+playerParams\s*=\s*(\{.+?\})\s*;\s*\n", resp.text)
        if not m:
            return None
        player = json.loads(m.group(1))
        data = (player.get("params") or [{}])[0]
        candidates: list[tuple[int, str]] = []
        for k, v in data.items():
            if isinstance(v, str) and v.startswith("http") and k.startswith(("url", "cache")):
                hm = re.match(r"^(?:url|cache)(\d+)", k)
                height = int(hm.group(1)) if hm else 0
                candidates.append((height, v))
        if not candidates:
            return None
        candidates.sort(key=lambda x: x[0], reverse=True)
        mp4_url = candidates[0][1]
        out_path = work_dir / "raw.mp4"
        with requests.get(mp4_url, headers=HTTP_HEADERS, stream=True, timeout=180) as dl:
            dl.raise_for_status()
            with out_path.open("wb") as fh:
                for chunk in dl.iter_content(chunk_size=1024 * 256):
                    if chunk:
                        fh.write(chunk)
        return out_path if out_path.exists() and out_path.stat().st_size > 0 else None
    except Exception:
        return None


class VideoUnavailableError(RuntimeError):
    """Raised when VK video is restricted, deleted, private, or cannot be downloaded."""


def download_video(item: dict[str, Any], work_dir: Path) -> Path:
    out_tmpl = str(work_dir / "raw.%(ext)s")
    fmt = "bv*[ext=mp4]+ba[ext=m4a]/b[ext=mp4]/bv*+ba/b"
    last_err = ""
    for url in candidate_urls(item):
        for attempt in range(3):
            for f in work_dir.glob("raw.*"):
                f.unlink(missing_ok=True)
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
                fmt,
                "--retries",
                "3",
                "--socket-timeout",
                "20",
                "-o",
                out_tmpl,
                url,
            ]
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
            if proc.returncode == 0:
                files = sorted(work_dir.glob("raw.*"), key=lambda p: p.stat().st_size, reverse=True)
                for f in files:
                    if f.suffix.lower() in (".mp4", ".mkv", ".webm", ".mov") and f.stat().st_size > 0:
                        return f
            last_err = (proc.stderr or proc.stdout or "yt-dlp failed")[:240]
            if "NoneType" in last_err and "split" in last_err:
                direct = download_direct_vk_mp4_fallback(url, work_dir)
                if direct:
                    return direct
                break
            if any(k in last_err.lower() for k in ("access restricted", "restricted by", "private video")):
                raise VideoUnavailableError(f"Video {item['id']} unavailable/restricted on VK: {last_err}")
            time.sleep(1.5 * (2**attempt))
    if any(k in last_err.lower() for k in ("access restricted", "restricted", "private", "unavailable", "not found", "copyright", "deleted", "403", "404")):
        raise VideoUnavailableError(f"Video {item['id']} unavailable across all VK URLs: {last_err}")
    raise RuntimeError(f"Failed to download video {item['id']}: {last_err}")


def probe_media(path: Path) -> dict[str, Any]:
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-show_entries",
        "stream=codec_type,width,height:format=duration",
        "-of",
        "json",
        str(path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
    info = {"duration": 0.0, "width": 0, "height": 0, "has_audio": False}
    if proc.returncode != 0:
        return info
    try:
        data = json.loads(proc.stdout)
        info["duration"] = float((data.get("format") or {}).get("duration") or 0.0)
        for st in data.get("streams") or []:
            if st.get("codec_type") == "video" and not info["width"]:
                info["width"] = int(st.get("width") or 0)
                info["height"] = int(st.get("height") or 0)
            elif st.get("codec_type") == "audio":
                info["has_audio"] = True
    except Exception:
        pass
    return info


def apply_light_ffmpeg_edit(raw_path: Path, work_dir: Path) -> tuple[Path, dict[str, Any]]:
    meta = probe_media(raw_path)
    out_path = work_dir / "edited.mp4"

    vf = (
        "scale=trunc(iw*1.05/2)*2:trunc(ih*1.05/2)*2,"
        "crop=trunc(iw/1.05/2)*2:trunc(ih/1.05/2)*2,"
        "eq=contrast=1.04:saturation=1.08:brightness=0.01,"
        "setpts=PTS/1.03"
    )
    cmd = [
        "ffmpeg",
        "-y",
        "-i",
        str(raw_path),
        "-map_metadata",
        "-1",
        "-map_chapters",
        "-1",
        "-fflags",
        "+bitexact",
        "-vf",
        vf,
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        "22",
        "-pix_fmt",
        "yuv420p",
    ]
    if meta["has_audio"]:
        cmd.extend(["-af", "atempo=1.03", "-c:a", "aac", "-b:a", "128k"])
    else:
        cmd.append("-an")
    cmd.extend(["-movflags", "+faststart", str(out_path)])

    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=420)
    if proc.returncode != 0 or not out_path.exists() or out_path.stat().st_size == 0:
        # Self-healing fallback: clean metadata-stripped re-encode without crop/tempo filters
        fallback_cmd = [
            "ffmpeg",
            "-y",
            "-i",
            str(raw_path),
            "-map_metadata",
            "-1",
            "-map_chapters",
            "-1",
            "-vf",
            "scale=trunc(iw/2)*2:trunc(ih/2)*2",
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-crf",
            "22",
            "-pix_fmt",
            "yuv420p",
            *(["-c:a", "aac", "-b:a", "128k"] if meta["has_audio"] else ["-an"]),
            "-movflags",
            "+faststart",
            str(out_path),
        ]
        fb_proc = subprocess.run(fallback_cmd, capture_output=True, text=True, timeout=420)
        if fb_proc.returncode != 0 or not out_path.exists() or out_path.stat().st_size == 0:
            raise RuntimeError(f"FFmpeg edit failed: {(fb_proc.stderr or proc.stderr or '')[-300:]}")
    edited_meta = probe_media(out_path)
    return out_path, edited_meta


def clean_caption_text(raw: str) -> str:
    text = (raw or "").strip()
    text = re.sub(r"https?://\S+", "", text)
    text = re.sub(r"@[A-Za-z0-9_.-]+", "", text)
    text = re.sub(r"[А-Яа-яЁё]+", "", text)
    text = re.sub(r"[ \t]+\n", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def generate_english_caption(
    item: dict[str, Any],
    gemini_key: str | None,
    secrets: list[str],
    groq_key: str | None = None,
    dub_context: str | None = None,
) -> str:
    source_parts = []
    if item.get("title") and not item["title"].startswith("Clip by "):
        source_parts.append(item["title"])
    if item.get("description"):
        source_parts.append(item["description"])
    if dub_context:
        source_parts.append(f"Video audio/scene context: {dub_context}")
    source_text = "\n".join(source_parts).strip()

    prompt = (
        "Write a Facebook Reels/Post caption in natural, engaging 100% English for a Tier-1 US/UK audience.\n"
        "Requirements:\n"
        "- 1 to 2 short lines describing the moment/mood based on the input.\n"
        "- Followed by a blank line and 5 to 8 relevant English hashtags.\n"
        "- Strictly Facebook Policy-Safe: NO engagement bait (never ask to like, comment, share, follow, or subscribe), "
        "NO spammy claims, NO URLs, NO @handles, NO Russian or Cyrillic characters.\n"
        "- Return ONLY the final caption and hashtags, nothing else.\n\n"
        f"Media type: {'Short vertical clip' if item.get('is_clip') else item.get('kind', 'video')}\n"
        f"Content context: {source_text or '(No caption text provided; write a warm, relatable everyday lifestyle/home life moment caption.)'}"
    )

    if gemini_key:
        for model in GEMINI_MODELS:
            for attempt in range(2):
                try:
                    resp = requests.post(
                        f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",
                        headers={"Content-Type": "application/json", "x-goog-api-key": gemini_key},
                        json={"contents": [{"parts": [{"text": prompt}]}]},
                        timeout=25,
                    )
                    if resp.status_code == 200:
                        data = resp.json()
                        cand = data["candidates"][0]["content"]["parts"][0]["text"]
                        cleaned = clean_caption_text(cand)
                        if cleaned and len(cleaned) >= 12:
                            return cleaned[:1900]
                    elif resp.status_code in (429, 500, 503):
                        time.sleep(1.5 * (attempt + 1))
                        continue
                    else:
                        break
                except Exception as exc:
                    print(f"[warn] Gemini {model} failed: {redact_secrets(str(exc), secrets)}", file=sys.stderr)
                    break

    if groq_key:
        for model in GROQ_CHAT_MODELS:
            try:
                resp = requests.post(
                    "https://api.groq.com/openai/v1/chat/completions",
                    headers={"Authorization": f"Bearer {groq_key}", "Content-Type": "application/json"},
                    json={"model": model, "temperature": 0.4, "messages": [{"role": "user", "content": prompt}]},
                    timeout=25,
                )
                if resp.status_code == 200:
                    cand = resp.json()["choices"][0]["message"]["content"]
                    cleaned = clean_caption_text(cand)
                    if cleaned and len(cleaned) >= 12:
                        return cleaned[:1900]
            except Exception as exc:
                print(f"[warn] Groq caption {model} failed: {redact_secrets(str(exc), secrets)}", file=sys.stderr)

    # Fallback: deep-translator + clean English hashtags
    translated = ""
    if source_text:
        try:
            from deep_translator import GoogleTranslator

            translated = GoogleTranslator(source="auto", target="en").translate(source_text[:1200]) or ""
        except Exception as exc:
            print(f"[warn] deep-translator fallback error: {exc}", file=sys.stderr)
    cleaned_en = clean_caption_text(translated)
    if not cleaned_en:
        cleaned_en = "Cozy everyday lifestyle moments."
    hashtags = "#EverydayStyle #LifestyleVibes #DailyMoments #HomeLife #SimpleJoys #CozyLiving"
    return f"{cleaned_en}\n\n{hashtags}"[:1900]


def rewind_file_kwargs(kwargs: dict[str, Any]) -> None:
    data_arg = kwargs.get("data")
    if hasattr(data_arg, "seek"):
        data_arg.seek(0)
    files_arg = kwargs.get("files")
    if isinstance(files_arg, dict):
        for val in files_arg.values():
            if isinstance(val, tuple) and len(val) >= 2 and hasattr(val[1], "seek"):
                val[1].seek(0)
            elif hasattr(val, "seek"):
                val.seek(0)


def fb_post(url: str, secrets: list[str], **kwargs: Any) -> dict[str, Any]:
    last_err: Exception | None = None
    for attempt in range(3):
        try:
            rewind_file_kwargs(kwargs)
            resp = requests.post(url, **kwargs)
            data = resp.json() if resp.content else {}
            if resp.status_code >= 400 or "error" in data:
                err_msg = data.get("error", {}).get("message") or resp.text[:300]
                raise RuntimeError(f"FB API HTTP {resp.status_code}: {err_msg}")
            return data
        except Exception as exc:
            last_err = exc
            if attempt < 2:
                time.sleep(2 * (2**attempt))
    raise RuntimeError(redact_secrets(str(last_err), secrets))


def publish_facebook_reel(page_id: str, page_token: str, video_path: Path, caption: str, secrets: list[str]) -> str:
    # Step 1: Initialize upload session
    start_data = fb_post(
        f"https://graph.facebook.com/{FB_GRAPH_VERSION}/{page_id}/video_reels",
        secrets,
        data={"upload_phase": "start", "access_token": page_token},
        timeout=30,
    )
    video_id = start_data.get("video_id")
    upload_url = start_data.get("upload_url") or f"https://rupload.facebook.com/video-upload/{FB_GRAPH_VERSION}/{video_id}"
    if not video_id:
        raise RuntimeError(f"Reels start did not return video_id: {start_data}")

    # Step 2: Binary upload
    file_size = video_path.stat().st_size
    with video_path.open("rb") as fh:
        up_data = fb_post(
            upload_url,
            secrets,
            headers={
                "Authorization": f"OAuth {page_token}",
                "offset": "0",
                "file_size": str(file_size),
            },
            data=fh,
            timeout=300,
        )
    if up_data.get("success") is False:
        raise RuntimeError(f"Reels binary upload unsuccessful: {up_data}")

    # Step 3: Finish & publish
    finish_data = fb_post(
        f"https://graph.facebook.com/{FB_GRAPH_VERSION}/{page_id}/video_reels",
        secrets,
        data={
            "upload_phase": "finish",
            "video_id": str(video_id),
            "video_state": "PUBLISHED",
            "description": caption,
            "access_token": page_token,
        },
        timeout=60,
    )
    if finish_data.get("success") is False:
        raise RuntimeError(f"Reels finish unsuccessful: {finish_data}")
    return str(video_id)


def publish_facebook_video(page_id: str, page_token: str, video_path: Path, caption: str, secrets: list[str]) -> str:
    with video_path.open("rb") as fh:
        data = fb_post(
            f"https://graph.facebook.com/{FB_GRAPH_VERSION}/{page_id}/videos",
            secrets,
            data={"description": caption, "access_token": page_token},
            files={"source": (video_path.name, fh, "video/mp4")},
            timeout=300,
        )
    return str(data.get("id") or "published")


def sanitize_photo_strip_metadata(raw_bytes: bytes, out_path: Path) -> Path:
    """Re-encode image as brand-new RGB JPEG with subtle visual polish and 100% EXIF/XMP/metadata stripped."""
    try:
        from PIL import Image, ImageEnhance, ImageOps

        in_tmp = out_path.with_name("raw_in.bin")
        in_tmp.write_bytes(raw_bytes)
        with Image.open(in_tmp) as im:
            im = ImageOps.exif_transpose(im).convert("RGB")
            im = ImageEnhance.Contrast(im).enhance(1.03)
            im = ImageEnhance.Color(im).enhance(1.05)
            # Copy pixel data into a fresh Image instance so zero metadata/info blocks survive
            clean = Image.new("RGB", im.size)
            clean.paste(im)
            clean.save(out_path, format="JPEG", quality=95, optimize=True)
        in_tmp.unlink(missing_ok=True)
        if out_path.exists() and out_path.stat().st_size > 0:
            return out_path
    except Exception as exc:
        print(f"[warn] Pillow metadata strip fallback: {exc}", file=sys.stderr)
    out_path.write_bytes(raw_bytes)
    return out_path


def fb_upload_single_photo(
    page_id: str,
    page_token: str,
    photo_url: str,
    caption: str | None,
    published: bool,
    secrets: list[str],
) -> dict[str, Any]:
    """Always download, strip 100% EXIF/metadata, and binary-upload fresh JPEG so FB treats it as brand-new media."""
    img_resp = requests.get(photo_url, headers=HTTP_HEADERS, timeout=30)
    img_resp.raise_for_status()
    with tempfile.TemporaryDirectory(prefix="vk_img_") as td:
        img_path = sanitize_photo_strip_metadata(img_resp.content, Path(td) / "clean_photo.jpg")
        form_data: dict[str, Any] = {"access_token": page_token}
        if not published:
            form_data["published"] = "false"
        if caption is not None:
            form_data["caption"] = caption
        with img_path.open("rb") as fh:
            return fb_post(
                f"https://graph.facebook.com/{FB_GRAPH_VERSION}/{page_id}/photos",
                secrets,
                data=form_data,
                files={"source": ("photo.jpg", fh, "image/jpeg")},
                timeout=60,
            )


def publish_facebook_photos(page_id: str, page_token: str, photo_urls: list[str], caption: str, secrets: list[str]) -> str:
    if len(photo_urls) == 1:
        data = fb_upload_single_photo(page_id, page_token, photo_urls[0], caption, True, secrets)
        return str(data.get("post_id") or data.get("id") or "published")

    attached: dict[str, str] = {}
    for idx, purl in enumerate(photo_urls[:10]):
        up = fb_upload_single_photo(page_id, page_token, purl, None, False, secrets)
        if up.get("id"):
            attached[f"attached_media[{idx}]"] = json.dumps({"media_fbid": str(up["id"])})
    feed_data = fb_post(
        f"https://graph.facebook.com/{FB_GRAPH_VERSION}/{page_id}/feed",
        secrets,
        data={"message": caption, "access_token": page_token, **attached},
        timeout=60,
    )
    return str(feed_data.get("id") or "published")


def resolve_page_access_token(page_id: str, token: str, secrets: list[str]) -> str:
    """Ensure we have a Page Access Token even if ROUTES_JSON holds a User Access Token."""
    try:
        me = requests.get(
            f"https://graph.facebook.com/{FB_GRAPH_VERSION}/me",
            params={"fields": "id", "access_token": token},
            timeout=20,
        ).json()
        if str(me.get("id") or "") == str(page_id):
            return token

        acc = requests.get(
            f"https://graph.facebook.com/{FB_GRAPH_VERSION}/me/accounts",
            params={"fields": "id,access_token", "limit": "100", "access_token": token},
            timeout=20,
        ).json()
        for page in acc.get("data") or []:
            if str(page.get("id") or "") == str(page_id) and page.get("access_token"):
                page_tok = str(page["access_token"]).strip()
                secrets.append(page_tok)
                return page_tok
    except Exception as exc:
        print(f"[warn] Page token resolution check failed: {redact_secrets(str(exc), secrets)}", file=sys.stderr)
    return token


def deliver_item(
    route: dict[str, Any],
    item: dict[str, Any],
    vk_token: str,
    gemini_key: str | None,
    secrets: list[str],
    groq_key: str | None = None,
    engine_holder: dict[str, Any] | None = None,
) -> None:
    page_id = str(route["fb_page_id"]).strip()
    raw_page_token = str(route["fb_page_token"]).strip()
    page_token = resolve_page_access_token(page_id, raw_page_token, secrets)

    enrich_video_text(item, vk_token, secrets)
    if item.get("restricted"):
        raise VideoUnavailableError(f"Video {item['id']} is restricted by its creator on VK.")

    if item["kind"] == "photo":
        caption = generate_english_caption(item, gemini_key, secrets, groq_key=groq_key)
        fb_id = publish_facebook_photos(page_id, page_token, item["photo_urls"], caption, secrets)
        print(f"[ok] [{route['name']}] published metadata-wiped photo post {item['id']} -> FB {fb_id}")
        return

    route_name = str(route.get("name") or "").strip()
    use_marina_dub = (route_name in MARINA_DUB_ROUTES or bool(route.get("enable_dubbing"))) and bool(groq_key)

    with tempfile.TemporaryDirectory(prefix="vk_fb_") as tmp:
        work_dir = Path(tmp)
        raw_video = download_video(item, work_dir)
        edited_video: Path | None = None
        dub_context: str | None = None
        dub_mode = "original"

        if use_marina_dub:
            try:
                from marina_dub import KokoroFemaleVoiceEngine, dub_marina_video

                if engine_holder is not None and "kokoro" not in engine_holder:
                    engine_holder["kokoro"] = KokoroFemaleVoiceEngine()
                active_engine = engine_holder.get("kokoro") if engine_holder is not None else None
                dub_out = work_dir / "dubbed_edited.mp4"
                ctx_text = " | ".join(
                    x for x in (item.get("title"), item.get("description")) if x and not x.startswith("Clip by ")
                )
                dub_res = dub_marina_video(
                    raw_video=raw_video,
                    out_mp4=dub_out,
                    context_text=ctx_text,
                    groq_key=groq_key or "",
                    gemini_key=gemini_key,
                    engine=active_engine,
                )
                if dub_res.get("dubbed") and dub_out.exists() and dub_out.stat().st_size > 0:
                    edited_video = dub_out
                    dub_mode = "dubbed_kokoro"
                    parts = [dub_res.get("scene_summary") or "", dub_res.get("en_script") or ""]
                    dub_context = " ".join(p for p in parts if p).strip()[:900] or None
                    print(f"[info] [{route_name}] Dubbed {item['id']} cleanly (Creator BGM + Kokoro-82M)")
                else:
                    print(f"[info] [{route_name}] {item['id']} classified '{dub_res.get('reason')}'; keeping original music + edit")
            except Exception as exc:
                print(
                    f"[warn] [{route_name}] Marina dub fallback to standard edit for {item['id']}: {redact_secrets(str(exc), secrets)}",
                    file=sys.stderr,
                )

        if edited_video is None:
            edited_video, meta = apply_light_ffmpeg_edit(raw_video, work_dir)
        else:
            meta = probe_media(edited_video)

        caption = generate_english_caption(item, gemini_key, secrets, groq_key=groq_key, dub_context=dub_context)
        dur = meta["duration"] or float(item.get("duration") or 0)
        size_mb = edited_video.stat().st_size / (1024 * 1024)

        if dur <= 90.0:
            try:
                fb_id = publish_facebook_reel(page_id, page_token, edited_video, caption, secrets)
                print(f"[ok] [{route['name']}] published Reel {item['id']} [{dub_mode}] ({size_mb:.2f} MB, {dur:.1f}s) -> FB {fb_id}")
                return
            except Exception as exc:
                print(
                    f"[warn] [{route['name']}] Reels API failed ({redact_secrets(str(exc), secrets)}), trying Page Videos API",
                    file=sys.stderr,
                )

        fb_id = publish_facebook_video(page_id, page_token, edited_video, caption, secrets)
        print(f"[ok] [{route['name']}] published Video {item['id']} [{dub_mode}] ({size_mb:.2f} MB, {dur:.1f}s) -> FB {fb_id}")


def load_state(path: Path) -> dict[str, list[str]]:
    if not path.exists():
        return {"routes": {}}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        routes = data.get("routes")
        if isinstance(routes, dict):
            return {"routes": {str(k): [str(x) for x in v] for k, v in routes.items() if isinstance(v, list)}}
    except Exception:
        pass
    return {"routes": {}}


def save_state(path: Path, state: dict[str, list[str]]) -> None:
    trimmed = {k: v[-MAX_IDS_PER_ROUTE:] for k, v in state.items()}
    path.write_text(json.dumps({"routes": trimmed}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def process_route(
    route: dict[str, Any],
    route_ids: list[str],
    state_routes: dict[str, list[str]],
    posted_path: Path,
    default_vk_token: str | None,
    gemini_key: str | None,
    force_test_latest: bool,
    secrets: list[str],
    groq_key: str | None = None,
    engine_holder: dict[str, Any] | None = None,
) -> None:
    name = str(route["name"]).strip()
    vk_token = (route.get("vk_token") or default_vk_token or "").strip()
    if not vk_token:
        raise RuntimeError(f"Route '{name}' has no vk_token and global VK_TOKEN is empty.")

    items = fetch_route_items(route, vk_token, secrets)
    if not items:
        print(f"[info] [{name}] No items found.")
        return

    seen = set(route_ids)
    if force_test_latest:
        video_items = [it for it in items if it["kind"] == "video"]
        target_item = video_items[-1] if video_items else items[-1]
        print(f"[info] [{name}] force_test_latest: publishing newest item {target_item['id']} and marking {len(items)} seen.")
        deliver_item(route, target_item, vk_token, gemini_key, secrets, groq_key=groq_key, engine_holder=engine_holder)
        merged = list(dict.fromkeys([*route_ids, *[it["id"] for it in items]]))
        state_routes[name] = merged[-MAX_IDS_PER_ROUTE:]
        save_state(posted_path, state_routes)
        return

    if not route_ids:
        newest = items[-1]
        print(f"[info] [{name}] First-run bootstrap: delivering {newest['id']} and marking {len(items) - 1} older seen.")
        deliver_item(route, newest, vk_token, gemini_key, secrets, groq_key=groq_key, engine_holder=engine_holder)
        ordered_ids = [it["id"] for it in items if it["id"] != newest["id"]] + [newest["id"]]
        state_routes[name] = ordered_ids[-MAX_IDS_PER_ROUTE:]
        save_state(posted_path, state_routes)
        return

    unseen = [it for it in items if it["id"] not in seen]
    if not unseen:
        print(f"[info] [{name}] No new items (checked {len(items)}).")
        return

    print(f"[info] [{name}] Found {len(unseen)} new item(s).")
    for item in unseen:
        try:
            deliver_item(route, item, vk_token, gemini_key, secrets, groq_key=groq_key, engine_holder=engine_holder)
        except VideoUnavailableError as exc:
            print(f"[warn] [{name}] Skipping restricted/unavailable item {item['id']}: {redact_secrets(str(exc), secrets)}", file=sys.stderr)
        route_ids.append(item["id"])
        state_routes[name] = route_ids[-MAX_IDS_PER_ROUTE:]
        save_state(posted_path, state_routes)


def main() -> int:
    raw_routes = os.environ.get("ROUTES_JSON", "").strip()
    default_vk_token = os.environ.get("VK_TOKEN", "").strip() or None
    gemini_key = os.environ.get("GEMINI_API_KEY", "").strip() or None
    groq_key = os.environ.get("GROQ_API_KEY", "").strip() or None
    force_test_latest = os.environ.get("FORCE_TEST_LATEST", "").strip().lower() in ("1", "true", "yes")
    posted_path = Path(os.environ.get("POSTED_IDS_FILE", Path(__file__).resolve().parent / "posted_ids.json"))

    if not raw_routes:
        print("Error: ROUTES_JSON environment variable is required.", file=sys.stderr)
        return 1

    routes = json.loads(raw_routes)
    if not isinstance(routes, list) or not routes:
        print("Error: ROUTES_JSON must be a non-empty JSON array.", file=sys.stderr)
        return 1

    secrets = collect_secrets(routes, [default_vk_token, gemini_key, groq_key])
    state = load_state(posted_path)
    state_routes = state["routes"]
    engine_holder: dict[str, Any] = {}

    had_error = False
    for route in routes:
        name = str(route.get("name") or route.get("vk_target") or "unnamed").strip()
        try:
            route_ids = list(state_routes.get(name, []))
            process_route(
                route=route,
                route_ids=route_ids,
                state_routes=state_routes,
                posted_path=posted_path,
                default_vk_token=default_vk_token,
                gemini_key=gemini_key,
                force_test_latest=force_test_latest,
                secrets=secrets,
                groq_key=groq_key,
                engine_holder=engine_holder,
            )
        except Exception as exc:
            had_error = True
            print(f"[error] Route '{name}' failed: {redact_secrets(str(exc), secrets)}", file=sys.stderr)

    return 1 if had_error else 0


if __name__ == "__main__":
    raise SystemExit(main())
