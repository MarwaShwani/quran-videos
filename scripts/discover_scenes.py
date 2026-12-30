#!/usr/bin/env python3
"""Search Pixabay for scenes of the "window light" theme (sunlight through a
window or sheer curtain, a prayer rug, a quiet dim room) and write numbered
contact sheets, so the scenes in scenes.json can be picked by eye.

Usage: discover_scenes.py OUT_DIR   (needs PIXABAY_API_KEY)
"""
import io
import json
import math
import os
import pathlib
import sys
import time

import requests
from PIL import Image, ImageDraw

KEY = os.environ["PIXABAY_API_KEY"]
VIDEO_Q = ["window curtain", "curtain sunlight", "curtain wind", "window sunset", "window sunrise",
           "window sea view", "window rain", "window light room", "sunbeam room", "prayer rug",
           "prayer mat", "mosque interior", "mosque window", "quran", "sunlight floor",
           "window shadow", "window snow", "window view nature", "balcony sunset", "lantern window",
           "candle window", "dust light rays", "shadow leaves wall", "window night", "ramadan"]
PHOTO_Q = ["window curtain sunlight", "window sunset room", "open window view", "sunlight room floor",
           "prayer rug", "mosque interior light", "mosque window", "window sea sunset",
           "window shadow wall", "old window sunrise", "curtain light", "quran window",
           "window rain dark", "sun rays window", "arabic window light"]
BLOCK = set("woman women man men girl boy child children people person human face model couple kid "
            "baby lady family portrait bikini fashion wedding dance church cross christmas temple buddha "
            "statue wine beer alcohol cat dog bride hand hands jesus christ christianity altar".split())


def get(url, **params):
    for k in range(5):
        r = requests.get(url, params={"key": KEY, "safesearch": "true", **params}, timeout=60)
        if r.status_code == 429:
            time.sleep(15 * (k + 1))
            continue
        if r.status_code != 200:              # never print the URL: it holds the key
            print("HTTP", r.status_code, params.get("q"))
            return []
        return r.json().get("hits", [])
    return []


def blocked(hit):
    return bool({w for t in hit.get("tags", "").lower().split(",") for w in t.split()} & BLOCK)


def sheet(items, path, cols=10, tw=200, th=300):
    rows = math.ceil(len(items) / cols)
    im = Image.new("RGB", (cols * tw, rows * (th + 18)), "white")
    d = ImageDraw.Draw(im)
    for i, it in enumerate(items):
        try:
            t = Image.open(io.BytesIO(requests.get(it["thumb"], timeout=60).content)).convert("RGB")
        except Exception as e:  # noqa
            print("thumb failed", it["id"], type(e).__name__)
            continue
        t.thumbnail((tw - 4, th - 4))
        x, y = (i % cols) * tw, (i // cols) * (th + 18)
        im.paste(t, (x + 2, y + 2))
        d.text((x + 4, y + th), f"{it['id']} {it['w']}x{it['h']} {it.get('dur', '')}", fill="black")
    im.save(path, quality=82)


def main():
    out = pathlib.Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    found = {"video": [], "photo": []}
    seen = set()
    for q in VIDEO_Q:
        for h in get("https://pixabay.com/api/videos/", q=q, per_page=30):
            v = max((x for x in h["videos"].values() if x.get("url")), key=lambda x: x["height"])
            if h["id"] in seen or blocked(h) or h["duration"] < 6 or v["height"] < 1080:
                continue
            seen.add(h["id"])
            found["video"].append({"id": h["id"], "q": q, "tags": h["tags"], "w": v["width"], "h": v["height"],
                                   "dur": h["duration"], "thumb": h["videos"]["tiny"].get("thumbnail"),
                                   "page": h["pageURL"], "ai": h.get("isAiGenerated")})
    seen = set()
    for q in PHOTO_Q:
        for h in get("https://pixabay.com/api/", q=q, per_page=40, orientation="vertical", image_type="photo"):
            if h["id"] in seen or blocked(h) or h["imageHeight"] < 1900:
                continue
            seen.add(h["id"])
            found["photo"].append({"id": h["id"], "q": q, "tags": h["tags"], "w": h["imageWidth"],
                                   "h": h["imageHeight"], "thumb": h["webformatURL"], "page": h["pageURL"],
                                   "ai": h.get("isAiGenerated")})
    for kind, items in found.items():
        print(kind, len(items))
        th = 130 if kind == "video" else 300
        per = 120 if kind == "video" else 60
        for p in range(0, len(items), per):
            sheet(items[p:p + per], out / f"{kind}_{p // per:02d}.jpg", th=th)
    (out / "candidates.json").write_text(json.dumps(found, ensure_ascii=False, indent=1), encoding="utf-8")


main()
