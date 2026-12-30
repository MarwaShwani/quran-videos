#!/usr/bin/env python3
"""Build a batch of short Quran recitation videos over nature backgrounds.

Each clip is a run of consecutive ayat from one surah (never cut mid-ayah),
roughly 30-60 seconds long, recited by the reciter set in config.json, laid
over a nature video from Pixabay, with the surah name and ayah range on top.

Outputs (in --out):
  *.mp4           the rendered clips
  manifest.json   one entry per clip: file, url, surah, ayah range, caption,
                  planned publish time, background credit
The reading position is advanced in state.json so the next batch continues
where this one stopped.
"""
import argparse
import datetime as dt
import json
import os
import pathlib
import random
import subprocess
import sys
import time
from zoneinfo import ZoneInfo

import requests
from PIL import Image, ImageDraw, ImageFilter, ImageFont, features

ROOT = pathlib.Path(__file__).resolve().parent.parent
CONFIG = json.loads((ROOT / "config.json").read_text(encoding="utf-8"))
STATE_PATH = ROOT / "state.json"
FONT_BOLD = str(ROOT / "fonts" / "Amiri-Bold.ttf")
FONT_REG = str(ROOT / "fonts" / "Amiri-Regular.ttf")

QURAN_API = "https://api.quran.com/api/v4"
AUDIO_BASE = "https://verses.quran.com/"
PIXABAY_API = "https://pixabay.com/api/videos/"

W, H = 1080, 1920
AR_DIGITS = str.maketrans("0123456789", "٠١٢٣٤٥٦٧٨٩")

session = requests.Session()
session.headers["User-Agent"] = "quran-videos/1.0 (+https://github.com)"


def redact(text):
    """Never let the Pixabay key reach the (public) build log."""
    key = os.environ.get("PIXABAY_API_KEY")
    text = str(text)
    return text.replace(key, "***") if key else text


def log(*a):
    print(redact(" ".join(str(x) for x in a)), flush=True)


def get_json(url, params=None, tries=5):
    for i in range(tries):
        try:
            r = session.get(url, params=params, timeout=60)
            if r.status_code == 429:
                time.sleep(10 * (i + 1))
                continue
            if r.status_code >= 400:
                log(f"  HTTP {r.status_code} from {url}: {r.text[:300]}")
                if 400 <= r.status_code < 500:
                    raise SystemExit(f"Request refused by {url} (HTTP {r.status_code})")
            r.raise_for_status()
            return r.json()
        except requests.RequestException as e:
            if i == tries - 1:
                raise
            log(f"  retry {url}: {e}")
            time.sleep(3 * (i + 1))


def download(url, path, tries=5):
    path = pathlib.Path(path)
    if path.exists() and path.stat().st_size > 0:
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".part")
    for i in range(tries):
        try:
            with session.get(url, stream=True, timeout=120) as r:
                r.raise_for_status()
                with open(tmp, "wb") as f:
                    for chunk in r.iter_content(1 << 16):
                        f.write(chunk)
            tmp.rename(path)
            return path
        except requests.RequestException as e:
            if i == tries - 1:
                raise
            log(f"  retry download {url}: {e}")
            time.sleep(3 * (i + 1))


def run(cmd):
    p = subprocess.run(cmd, capture_output=True, text=True)
    if p.returncode != 0:
        log("COMMAND FAILED:", " ".join(map(str, cmd)))
        log(p.stderr[-4000:])
        raise SystemExit(1)
    return p.stdout


def duration(path):
    out = run(["ffprobe", "-v", "error", "-show_entries", "format=duration",
               "-of", "default=nw=1:nk=1", str(path)])
    return float(out.strip())


# ---------------------------------------------------------------- Quran data

def reciter_block(kind):
    """Name of the config block whose reciter recites this kind of clip:
    featured clips use 'featured_reciter' when it is set, the khatma uses 'reciter'."""
    if kind == "featured" and CONFIG.get("featured_reciter"):
        return "featured_reciter"
    return "reciter"


def recitations(block="reciter"):
    """{style: recitation id on quran.com} for one reciter block,
    e.g. {"mujawwad": 8, "murattal": 9}."""
    return {k: int(v["id"]) for k, v in CONFIG[block]["recitations"].items()}


def load_chapters():
    data = get_json(f"{QURAN_API}/chapters", {"language": "ar"})
    return {c["id"]: c for c in data["chapters"]}


_audio_index = {}


def chapter_audio_urls(rec_id, chapter):
    if (rec_id, chapter) in _audio_index:
        return _audio_index[(rec_id, chapter)]
    urls, page = {}, 1
    while True:
        data = get_json(f"{QURAN_API}/recitations/{rec_id}/by_chapter/{chapter}",
                        {"per_page": 50, "page": page})
        for f in data["audio_files"]:
            u = f["url"]
            if u.startswith("//"):
                u = "https:" + u
            elif not u.startswith("http"):
                u = AUDIO_BASE + u.lstrip("/")
            urls[int(f["verse_key"].split(":")[1])] = u
        nxt = (data.get("pagination") or {}).get("next_page")
        if not nxt:
            break
        page = nxt
    _audio_index[(rec_id, chapter)] = urls
    return urls


class Audio:
    def __init__(self, rec_id, cache):
        self.rec_id, self.cache = rec_id, pathlib.Path(cache)
        self._dur = {}

    def path(self, chapter, ayah):
        url = chapter_audio_urls(self.rec_id, chapter)[ayah]
        ext = os.path.splitext(url.split("?")[0])[1] or ".mp3"
        return download(url, self.cache / f"{chapter:03d}{ayah:03d}{ext}")

    def dur(self, chapter, ayah):
        k = (chapter, ayah)
        if k not in self._dur:
            self._dur[k] = duration(self.path(chapter, ayah))
        return self._dur[k]


def whole_surah_if_short(s, ch, audio):
    """Total seconds of the whole surah (plus basmala) in the short-surah style,
    or None if the surah is too long to be one video."""
    cfg = CONFIG["short_surahs"]
    limit = cfg["max_seconds"]
    if s not in cfg.get("always", []) and ch["verses_count"] > 40:
        return None                      # obviously long - don't download it all
    total = 0.0
    if ch.get("bismillah_pre") and CONFIG["clip"]["prepend_basmala"]:
        total += audio.dur(1, 1)
    for x in range(1, ch["verses_count"] + 1):
        total += audio.dur(s, x)
        if total > limit and s not in cfg.get("always", []):
            return None
    return total


def advance(state, s, last, n):
    new = dict(state)
    if last >= n:
        if s == 114:
            new["next_surah"], new["next_ayah"] = 1, 1
            new["khatmas_completed"] = state.get("khatmas_completed", 0) + 1
        else:
            new["next_surah"], new["next_ayah"] = s + 1, 1
    else:
        new["next_surah"], new["next_ayah"] = s, last + 1
    return new


def plan_clip(state, chapters, audios):
    """Return (clip, new_state). A clip never crosses a surah boundary.

    audios: {style: Audio}. Al-Fatiha and short surahs become one whole-surah
    video in the short-surah style; everything else is cut into 30-60 s clips
    in the default style, never splitting an ayah."""
    s, a = state["next_surah"], state["next_ayah"]
    ch = chapters[s]
    n = ch["verses_count"]
    basmala = bool(ch.get("bismillah_pre") and CONFIG["clip"]["prepend_basmala"])

    if a == 1:
        short_style = CONFIG["short_surahs"]["style"]
        sa = audios[short_style]
        total = whole_surah_if_short(s, ch, sa)
        if total is not None:
            parts = ([sa.path(1, 1)] if basmala else []) + \
                    [sa.path(s, x) for x in range(1, n + 1)]
            keys = ([(1, 1, True)] if basmala else []) + [(s, x, False) for x in range(1, n + 1)]
            clip = {"surah_number": s, "surah_name": ch["name_arabic"], "from_ayah": 1,
                    "to_ayah": n, "whole_surah": True, "with_basmala": basmala,
                    "style": short_style, "audio_seconds": round(total, 2),
                    "parts": [str(p) for p in parts], "keys": keys}
            return clip, advance(state, s, n, n)

    style = CONFIG["reciter"]["default_style"]
    audio = audios[style]
    cmin = CONFIG["clip"]["min_seconds"]
    cmax = CONFIG["clip"]["max_seconds"]
    parts, total, keys = [], 0.0, []
    with_basmala = a == 1 and basmala
    if with_basmala:
        parts.append(audio.path(1, 1))
        keys.append((1, 1, True))
        total += audio.dur(1, 1)
    first, last = a, a - 1
    while a <= n:
        d = audio.dur(s, a)
        if last >= first and (total >= cmin or total + d > cmax):
            break
        parts.append(audio.path(s, a))
        keys.append((s, a, False))
        total += d
        last = a
        a += 1
    # Avoid leaving a tiny tail at the end of a surah: fold up to 3 short ayat in.
    remaining = list(range(last + 1, n + 1))
    if 0 < len(remaining) <= 3:
        rest = sum(audio.dur(s, x) for x in remaining)
        if rest < 15 and total + rest <= cmax + 15:
            for x in remaining:
                parts.append(audio.path(s, x))
                keys.append((s, x, False))
            total += rest
            last = n
    clip = {"surah_number": s, "surah_name": ch["name_arabic"], "from_ayah": first,
            "to_ayah": last, "whole_surah": first == 1 and last == n,
            "with_basmala": bool(with_basmala), "style": style,
            "audio_seconds": round(total, 2), "parts": [str(p) for p in parts],
            "keys": keys}
    return clip, advance(state, s, last, n)


# --------------------------------------------------------------- backgrounds

def build_library(lib_dir):
    key = os.environ.get("PIXABAY_API_KEY")
    if not key:
        raise SystemExit("PIXABAY_API_KEY secret is missing")
    bg = CONFIG["backgrounds"]
    blocked = set(bg["blocked_tags"])
    target = bg["library_size"]
    per_query = max(2, -(-target // len(bg["queries"])))
    lib_dir.mkdir(parents=True, exist_ok=True)
    raw_dir = lib_dir / "_raw"
    items, seen = [], set()
    for q in bg["queries"]:
        data = get_json(PIXABAY_API, {"key": key, "q": q, "video_type": "film",
                                      "safesearch": "true", "order": "popular",
                                      "per_page": 30})
        picked = 0
        for hit in data.get("hits", []):
            tags = {t.strip().lower() for t in hit.get("tags", "").split(",")}
            words = {w for t in tags for w in t.split()}
            if hit["id"] in seen or (tags | words) & blocked:
                continue
            if hit.get("duration", 0) < bg["min_duration"]:
                continue
            vids = hit["videos"]
            choice = None
            for size in ("medium", "large", "small"):
                v = vids.get(size) or {}
                if v.get("url") and v.get("height", 0) >= 720:
                    choice = v
                    break
            if not choice:
                continue
            seen.add(hit["id"])
            raw = download(choice["url"], raw_dir / f"{hit['id']}.mp4")
            out = lib_dir / f"bg_{hit['id']}.mp4"
            # Standardise: vertical 1080x1920, 30 fps, no audio, max 30 s.
            run(["ffmpeg", "-y", "-v", "error", "-i", str(raw), "-t", "30", "-an",
                 "-vf", f"scale={W}:{H}:force_original_aspect_ratio=increase,"
                        f"crop={W}:{H},fps=30,setsar=1",
                 "-c:v", "libx264", "-preset", "medium", "-crf", "22",
                 "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out)])
            raw.unlink(missing_ok=True)
            items.append({"file": out.name, "pixabay_id": hit["id"],
                          "page": hit.get("pageURL"), "user": hit.get("user"),
                          "query": q, "tags": hit.get("tags")})
            log(f"  background {len(items)}: {q} -> {hit.get('pageURL')}")
            picked += 1
            if picked >= per_query or len(items) >= target:
                break
        if len(items) >= target:
            break
        time.sleep(1)
    if not items:
        raise SystemExit("No background videos found on Pixabay")
    random.Random(42).shuffle(items)
    (lib_dir / "library.json").write_text(json.dumps(items, ensure_ascii=False, indent=2),
                                          encoding="utf-8")
    (lib_dir / ".new").write_text("1")
    try:
        raw_dir.rmdir()
    except OSError:
        pass
    return items


def load_library(lib_dir):
    meta = lib_dir / "library.json"
    if meta.exists():
        items = json.loads(meta.read_text(encoding="utf-8"))
        if all((lib_dir / it["file"]).exists() for it in items):
            log(f"Using existing background library ({len(items)} videos)")
            return items
    log("Building background library from Pixabay ...")
    return build_library(lib_dir)


# ------------------------------------------------------------------ graphics

def _font(path, size):
    if features.check("raqm"):
        return ImageFont.truetype(path, size, layout_engine=ImageFont.Layout.RAQM)
    return ImageFont.truetype(path, size)


def _shape(text):
    if features.check("raqm"):
        return text
    import arabic_reshaper
    from bidi.algorithm import get_display
    return get_display(arabic_reshaper.reshape(text))


def _draw_centered(layer, text, font, y, fill):
    d = ImageDraw.Draw(layer)
    t = _shape(text)
    kw = {"direction": "rtl"} if features.check("raqm") else {}
    box = d.textbbox((0, 0), t, font=font, **kw)
    x = (W - (box[2] - box[0])) // 2 - box[0]
    d.text((x, y), t, font=font, fill=fill, **kw)


def make_overlay(clip, path):
    img = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    # Soft dark bands behind the text so it stays readable on bright scenes.
    shade = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    sd = ImageDraw.Draw(shade)
    for y in range(0, 620):
        a = int(150 * (1 - y / 620) ** 1.4)
        sd.line([(0, y), (W, y)], fill=(0, 0, 0, a))
    for y in range(1180, 1700):
        a = int(110 * (1 - abs(y - 1440) / 260) ** 1.2) if abs(y - 1440) < 260 else 0
        sd.line([(0, y), (W, y)], fill=(0, 0, 0, a))
    img = Image.alpha_composite(img, shade)

    rc = CONFIG[reciter_block(clip.get("kind"))]
    rng = ayah_range_text(clip)
    texts = [
        (f"سورة {clip['surah_name']}", _font(FONT_BOLD, 120), 230, (255, 255, 255, 255)),
        (f"بصوت {rc['name_ar']}", _font(FONT_REG, 50), 420, (235, 235, 235, 255)),
        (rng, _font(FONT_BOLD, 72), 1380, (255, 255, 255, 255)),
    ]
    handle = CONFIG.get("overlay", {}).get("handle")
    glow = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    sharp = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    for t, f, y, col in texts:
        _draw_centered(glow, t, f, y, (0, 0, 0, 200))
        _draw_centered(sharp, t, f, y, col)
    if handle:
        f = ImageFont.truetype(FONT_REG, 40)
        d = ImageDraw.Draw(sharp)
        box = d.textbbox((0, 0), handle, font=f)
        d.text(((W - box[2]) // 2, 1500), handle, font=f, fill=(255, 255, 255, 190))
    glow = glow.filter(ImageFilter.GaussianBlur(8))
    img = Image.alpha_composite(img, glow)
    img = Image.alpha_composite(img, sharp)
    img.save(path)


def ayah_range_text(clip, for_caption=False):
    a, b = clip["from_ayah"], clip["to_ayah"]
    if clip.get("whole_surah"):
        return "كاملة" if for_caption else "السورة كاملة"
    if a == b:
        return f"الآية {str(a).translate(AR_DIGITS)}"
    return f"الآيات {str(a).translate(AR_DIGITS)} - {str(b).translate(AR_DIGITS)}"


def concat_audio(clip, work):
    lst = work / "concat.txt"
    lst.write_text("".join(f"file '{pathlib.Path(p).resolve()}'\n" for p in clip["parts"]),
                   encoding="utf-8")
    wav = work / "audio.wav"
    run(["ffmpeg", "-y", "-v", "error", "-f", "concat", "-safe", "0", "-i", str(lst),
         "-ar", "48000", "-ac", "2", str(wav)])
    return wav, duration(wav)


def render(clip, bg_path, overlay_path, out_path, work):
    lst = work / "concat.txt"
    # ffmpeg resolves relative paths against the list file, so always write absolute ones.
    lst.write_text("".join(f"file '{pathlib.Path(p).resolve()}'\n" for p in clip["parts"]),
                   encoding="utf-8")
    wav = work / "audio.wav"
    run(["ffmpeg", "-y", "-v", "error", "-f", "concat", "-safe", "0", "-i", str(lst),
         "-ar", "48000", "-ac", "2", str(wav)])
    a_dur = duration(wav)
    total = round(a_dur + 1.5, 2)          # 0.5 s lead-in, 1 s tail
    fo = max(total - 1.0, 0)
    vf = (f"[0:v]scale={W}:{H}:force_original_aspect_ratio=increase,crop={W}:{H},"
          f"setsar=1,fps=30,eq=brightness=-0.05:saturation=1.05[bg];"
          f"[bg][2:v]overlay=0:0:format=auto,"
          f"fade=t=in:st=0:d=0.6,fade=t=out:st={fo}:d=1.0,format=yuv420p[v];"
          f"[1:a]adelay=500|500,loudnorm=I=-14:TP=-1.5:LRA=11,"
          f"apad=whole_dur={total},afade=t=in:st=0:d=0.4,"
          f"afade=t=out:st={max(total - 0.8, 0)}:d=0.8[a]")
    run(["ffmpeg", "-y", "-v", "error",
         "-stream_loop", "-1", "-i", str(bg_path),
         "-i", str(wav),
         "-loop", "1", "-i", str(overlay_path),
         "-filter_complex", vf, "-map", "[v]", "-map", "[a]", "-t", str(total),
         "-c:v", "libx264", "-preset", "fast", "-crf", "21", "-r", "30",
         "-c:a", "aac", "-b:a", "192k", "-ar", "48000",
         "-movflags", "+faststart", str(out_path)])
    return total


# -------------------------------------------------------------------- caption

def caption(clip):
    c = CONFIG["caption"]
    rc = CONFIG[reciter_block(clip.get("kind"))]
    sets = c["hashtag_sets"]
    if clip.get("kind") == "featured":
        tags = list(sets[clip.get("cycle", 0) % len(sets)])
        # The hashtag sets name the khatma reciter; use the featured reciter's tag instead.
        old_tag, new_tag = CONFIG["reciter"].get("hashtag"), rc.get("hashtag")
        if old_tag and new_tag:
            tags = [new_tag if t == old_tag else t for t in tags]
        names = []
        for p in clip["featured_parts"]:
            names.append(p["surah_name"])
        tags.insert(1, c["surah_hashtag_prefix"] + names[0].replace(" ", "_"))
        if len(names) > 1:
            place = "سور " + " و".join(names)
        else:
            place = f"سورة {names[0]} | " + ayah_range_text(clip, for_caption=True)
        return c["featured_template"].format(hook=clip["hook"], place=place,
                                             reciter=rc["name_ar"], hashtags=" ".join(tags))
    tags = list(sets[clip.get("episode", 0) % len(sets)])
    tags.insert(1, c["surah_hashtag_prefix"] + clip["surah_name"].replace(" ", "_"))
    return c["khatma_template"].format(surah=clip["surah_name"],
                                       range=ayah_range_text(clip, for_caption=True),
                                       reciter=rc["name_ar"],
                                       episode=str(clip.get("episode", 0)).translate(AR_DIGITS),
                                       hashtags=" ".join(tags))


def plan_featured(state, chapters, audios):
    """Next clip from the featured list (wraps around; 'cycle' counts the laps).
    audios: {style: Audio} of the featured reciter."""
    items = CONFIG["featured"]["items"]
    i = state.get("next_featured", 0)
    item = items[i % len(items)]
    style = CONFIG[reciter_block("featured")]["default_style"]
    audio = audios[style]
    parts, keys, fparts, total = [], [], [], 0.0
    for s, a, b in item["parts"]:
        ch = chapters[s]
        if a == 1 and ch.get("bismillah_pre") and s != 1:
            parts.append(audio.path(1, 1))
            keys.append((1, 1, True))
            total += audio.dur(1, 1)
        for x in range(a, b + 1):
            parts.append(audio.path(s, x))
            keys.append((s, x, False))
            total += audio.dur(s, x)
        fparts.append({"surah_number": s, "surah_name": ch["name_arabic"], "from_ayah": a,
                       "to_ayah": b})
    first, last = item["parts"][0], item["parts"][-1]
    clip = {"kind": "featured", "hook": item["hook"], "cycle": i // len(items),
            "featured_parts": fparts,
            "surah_number": first[0], "surah_name": chapters[first[0]]["name_arabic"],
            "from_ayah": first[1], "to_ayah": first[2] if len(item["parts"]) == 1 else last[2],
            "whole_surah": len(item["parts"]) == 1 and first[1] == 1
                           and first[2] == chapters[first[0]]["verses_count"],
            "with_basmala": any(k[2] for k in keys), "style": style,
            "audio_seconds": round(total, 2), "parts": [str(p) for p in parts], "keys": keys}
    new = dict(state)
    new["next_featured"] = i + 1
    return clip, new


def slots(start_date, count, not_before=None):
    """Publish times: the configured times of day, starting on start_date,
    skipping any slot earlier than not_before."""
    sc = CONFIG["schedule"]
    tz = ZoneInfo(sc["timezone"])
    times = sc["times"][: sc["posts_per_day"]]
    out, day = [], start_date
    while len(out) < count:
        for t in times:
            hh, mm = map(int, t.split(":"))
            when = dt.datetime(day.year, day.month, day.day, hh, mm, tzinfo=tz)
            if not_before is None or when >= not_before:
                out.append(when.isoformat())
                if len(out) == count:
                    break
        day += dt.timedelta(days=1)
    return out


# ----------------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--count", type=int, default=7, help="khatma clips to build")
    ap.add_argument("--featured", type=int, default=0, help="featured clips to build")
    ap.add_argument("--start-date", required=True, help="YYYY-MM-DD of the first post")
    ap.add_argument("--not-before", default="",
                    help="ISO date-time; skip publish slots earlier than this")
    ap.add_argument("--tag", required=True, help="GitHub release tag for this batch")
    ap.add_argument("--out", default="out")
    ap.add_argument("--library", default="library")
    ap.add_argument("--work", default="work")
    ap.add_argument("--preview", action="store_true",
                    help="build the clip(s) without saving the reading position")
    ap.add_argument("--design", default="", help="override config design")
    ap.add_argument("--painting", type=int, default=-1,
                    help="force this painting or scene index (preview)")
    args = ap.parse_args()

    out, work, lib = (pathlib.Path(p).resolve() for p in (args.out, args.work, args.library))
    out.mkdir(parents=True, exist_ok=True)
    work.mkdir(parents=True, exist_ok=True)
    state = json.loads(STATE_PATH.read_text(encoding="utf-8"))
    log("Start position:", state)
    design = args.design or CONFIG.get("design", "nature_video")
    log("Design:", design)

    # {reciter block: {style: recitation id}} and {reciter block: {style: Audio}}
    rec_ids = {b: recitations(b) for b in ("reciter", reciter_block("featured"))}
    for b, ids in rec_ids.items():
        log(f"Reciter ({b}):", CONFIG[b]["name_ar"], ids)
    chapters = load_chapters()
    audios = {b: {style: Audio(rid, work / "audio" / str(rid)) for style, rid in ids.items()}
              for b, ids in rec_ids.items()}
    if design == "painting_words":
        import design_words as dw
        library = dw.load_paintings(lib, session, log)
        dw.contact_sheet(library, lib, out / "paintings_sheet.jpg") if args.preview else None
    elif design == "window_light":
        import design_scenes as ds
        import design_words as dw
        library = ds.load_scenes(lib, session, log)
        ds.contact_sheet(library, lib, out / "scenes_sheet.jpg") if args.preview else None
    else:
        library = load_library(lib)
    repo = os.environ.get("GITHUB_REPOSITORY", "OWNER/REPO")
    start = dt.date.fromisoformat(args.start_date)
    not_before = dt.datetime.fromisoformat(args.not_before) if args.not_before else None
    total_n = args.count + args.featured
    times = slots(start, total_n, not_before)
    kinds = ["khatma"] * args.count + ["featured"] * args.featured

    entries = []
    for i, kind in enumerate(kinds):
        block = reciter_block(kind)
        if kind == "featured":
            clip, state = plan_featured(state, chapters, audios[block])
            name = (f"f{state['next_featured']:03d}_{clip['surah_number']:03d}_"
                    f"{clip['from_ayah']:03d}-{clip['to_ayah']:03d}.mp4")
        else:
            clip, state = plan_clip(state, chapters, audios[block])
            clip["kind"] = "khatma"
            state["khatma_clips"] = state.get("khatma_clips", state.get("clips_made", 0)) + 1
            clip["episode"] = state["khatma_clips"]
            name = (f"{clip['surah_number']:03d}_{clip['from_ayah']:03d}-"
                    f"{clip['to_ayah']:03d}.mp4")
        if design == "painting_words":
            pi = args.painting if args.painting >= 0 and i == 0 else state.get("next_painting", 0)
            bg = library[pi % len(library)]
            if not (args.painting >= 0 and i == 0):
                state["next_painting"] = state.get("next_painting", 0) + 1
            wav, a_dur = concat_audio(clip, work)
            rid = rec_ids[block][clip["style"]]
            durs = [audios[block][clip["style"]].dur(s, a) for s, a, _ in clip["keys"]]
            items = dw.build_items(clip, clip["keys"], durs, get_json, rid)
            label = clip["hook"] if kind == "featured" else f"سورة {clip['surah_name']}"
            secs = dw.render(clip, bg, lib, items, wav, a_dur, out / name,
                             CONFIG.get("overlay", {}).get("handle"), label, log)
            credit = {"source": "Wikimedia Commons (public domain)", "page": bg.get("page"),
                      "title": bg.get("title")}
        elif design == "window_light":
            pi = args.painting if args.painting >= 0 and i == 0 else state.get("next_scene", 0)
            bg = library[pi % len(library)]
            if not (args.painting >= 0 and i == 0):
                state["next_scene"] = state.get("next_scene", 0) + 1
            wav, a_dur = concat_audio(clip, work)
            rid = rec_ids[block][clip["style"]]
            durs = [audios[block][clip["style"]].dur(s, a) for s, a, _ in clip["keys"]]
            items = dw.build_items(clip, clip["keys"], durs, get_json, rid)
            label = clip["hook"] if kind == "featured" else f"سورة {clip['surah_name']}"
            secs = ds.render(clip, bg, lib, items, wav, a_dur, out / name,
                             CONFIG.get("overlay", {}).get("handle"), label, log)
            credit = {"source": "Pixabay", "page": bg.get("page"), "scene": bg["id"]}
        else:
            bg = library[state["next_background"] % len(library)]
            state["next_background"] = state["next_background"] + 1
            ov = work / "overlay.png"
            make_overlay(clip, ov)
            secs = render(clip, lib / bg["file"], ov, out / name, work)
            credit = {"source": "Pixabay", "page": bg.get("page"), "user": bg.get("user")}
        state["clips_made"] = state.get("clips_made", 0) + 1
        entry = {
            "index": i,
            "file": name,
            "url": f"https://github.com/{repo}/releases/download/{args.tag}/{name}",
            "surah_number": clip["surah_number"],
            "surah_name": clip["surah_name"],
            "from_ayah": clip["from_ayah"],
            "to_ayah": clip["to_ayah"],
            "with_basmala": clip["with_basmala"],
            "whole_surah": clip["whole_surah"],
            "style": clip["style"],
            "reciter": CONFIG[block]["name_ar"],
            "recitation_id": rec_ids[block][clip["style"]],
            "design": design,
            "kind": kind,
            "hook": clip.get("hook"),
            "episode": clip.get("episode"),
            "seconds": secs,
            "publish_at": times[i],
            "caption": caption(clip),
            "background": credit,
        }
        entries.append(entry)
        log(f"[{i + 1}/{total_n}] {kind} {name}  {secs:.1f}s  {entry['publish_at']}")

    manifest = {"tag": args.tag, "created": dt.datetime.now(dt.timezone.utc).isoformat(),
                "recitation_ids": rec_ids["reciter"],
                "featured_recitation_ids": rec_ids[reciter_block("featured")],
                "start_date": args.start_date,
                "design": design, "posts": entries}
    (out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2),
                                       encoding="utf-8")
    if args.preview:
        log("Preview only - reading position NOT saved. Would be:", state)
        return
    STATE_PATH.write_text(json.dumps(state, ensure_ascii=False, indent=2) + "\n",
                          encoding="utf-8")
    log("Next position:", state)


if __name__ == "__main__":
    try:
        main()
    except SystemExit as e:
        if e.code not in (0, None):
            log("ERROR:", e.code)
            sys.exit(1)
    except Exception:
        import traceback
        log("ERROR:\n" + traceback.format_exc())
        sys.exit(1)
