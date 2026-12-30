"""'Window light' design (theme chosen by the account owner, 30 Dec 2026).

A quiet dim scene fills the frame: sunlight through a window or sheer curtain,
a prayer rug, a mosque interior, sunset over the sea. The Quran words appear in
sync with the recitation, as in design_words, in warm white.

scenes.json lists the Pixabay clips and photos. Each one is prepared once as a
silent, seamlessly looping 1080x1920 clip and kept in the "scenes" release.
"""
import json
import math
import os
import pathlib
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor

from PIL import Image, ImageEnhance, ImageStat

import design_words as dw

W, H, FPS = dw.W, dw.H, dw.FPS
ROOT = dw.ROOT
TARGET_LUMA = 62         # mean brightness (0-255) a scene is graded down to
PHOTO_LOOP = 24          # seconds of the breathing zoom on a photo
XF = 1.0                 # cross-fade that hides the loop point of a clip
SHADE = 150              # strength (0-255) of the dark cloud behind the words
WARM = (255, 246, 228)   # text colour

GRADE = ("eq=gamma={g:.3f}:saturation=0.92,colorbalance=rs=0.03:bs=-0.04:rm=0.03:bm=-0.03,"
         "vignette=angle=PI/4.6")


def _run(cmd):
    p = subprocess.run([str(c) for c in cmd], capture_output=True, text=True)
    if p.returncode:
        raise RuntimeError(p.stderr[-1500:])
    return p.stdout


def _gamma(im):
    """Gamma that brings a frame's mean brightness down to TARGET_LUMA (never up)."""
    m = ImageStat.Stat(im.convert("L")).mean[0]
    if m <= TARGET_LUMA:
        return 1.0
    lo, hi = 0.25, 1.0                     # ffmpeg eq: out = in ** (1 / gamma)
    hist = im.convert("L").histogram()
    n = sum(hist)
    for _ in range(20):
        g = (lo + hi) / 2
        mean = sum(c * 255 * (v / 255) ** (1 / g) for v, c in enumerate(hist)) / n
        lo, hi = (lo, g) if mean > TARGET_LUMA else (g, hi)
    return max(lo, 0.34)


def _encode_args(out):
    return ["-an", "-r", FPS, "-c:v", "libx264", "-preset", "medium", "-crf", "19",
            "-pix_fmt", "yuv420p", "-movflags", "+faststart", out]


def prepare_video(raw, x, out):
    dur = float(_run(["ffprobe", "-v", "error", "-show_entries", "format=duration",
                      "-of", "default=nw=1:nk=1", raw]))
    L = min(dur - 0.1, 31.0)
    crop = (f"scale={W}:{H}:force_original_aspect_ratio=increase:flags=lanczos,"
            f"crop={W}:{H}:(iw-{W})*{x}:(ih-{H})/2,setsar=1,fps={FPS}")
    still = out.with_suffix(".png")
    _run(["ffmpeg", "-y", "-v", "error", "-ss", L / 2, "-i", raw, "-vf", crop, "-frames:v", 1, still])
    g = _gamma(Image.open(still).convert("RGB"))
    still.unlink()
    # [XF..L] cross-faded into [0..XF]: the last frame runs straight into the first.
    fc = (f"[0:v]{crop},{GRADE.format(g=g)},format=yuv420p,split[a][b];"
          f"[a]trim={XF}:{L},setpts=PTS-STARTPTS,settb=1/{FPS}[m];"
          f"[b]trim=0:{XF},setpts=PTS-STARTPTS,settb=1/{FPS}[h];"
          f"[m][h]xfade=transition=fade:duration={XF}:offset={L - 2 * XF:.3f}[v]")
    _run(["ffmpeg", "-y", "-v", "error", "-i", raw, "-filter_complex", fc, "-map", "[v]", *_encode_args(out)])


def prepare_photo(raw, x, out):
    """A photo with a slow breathing zoom and a faint flicker of the light."""
    im = Image.open(raw).convert("RGB")
    zoom = 1.08
    base = dw.crop_vertical(im, x, zoom)
    g = _gamma(base)
    p = subprocess.Popen([str(c) for c in
                          ["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                           "-s", f"{W}x{H}", "-r", FPS, "-i", "-",
                           "-vf", GRADE.format(g=g), *_encode_args(out)]],
                         stdin=subprocess.PIPE)
    n = PHOTO_LOOP * FPS
    for f in range(n):
        ph = 2 * math.pi * f / n
        sc = zoom - (zoom - 1) * (0.5 - 0.5 * math.cos(ph))
        bw, bh = W * sc, H * sc
        cx, cy = base.width / 2, base.height / 2
        fr = base.transform((W, H), Image.EXTENT, (cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2),
                            Image.BICUBIC)
        light = 1 + 0.035 * math.sin(3 * ph) + 0.02 * math.sin(7 * ph + 1)
        p.stdin.write(ImageEnhance.Brightness(fr).enhance(light).tobytes())
    p.stdin.close()
    if p.wait():
        raise RuntimeError("ffmpeg failed on photo")


def _source_url(session, s):
    """Direct file link of a Pixabay item, looked up by id. The request holds
    the API key, so errors name only the scene."""
    url = "https://pixabay.com/api/" + ("videos/" if s["kind"] == "video" else "")
    r = session.get(url, params={"key": os.environ["PIXABAY_API_KEY"], "id": s["id"]}, timeout=60)
    if r.status_code != 200 or not r.json().get("hits"):
        raise RuntimeError(f"Pixabay lookup failed (HTTP {r.status_code})")
    hit = r.json()["hits"][0]
    if s["kind"] == "photo":
        return hit["largeImageURL"]
    vs = [v for v in hit["videos"].values() if v.get("url")]
    tall = [v for v in vs if v["height"] >= H]
    return (min(tall, key=lambda v: v["height"]) if tall else max(vs, key=lambda v: v["height"]))["url"]


def _prepare(s, lib, session, log):
    raw, tmp = lib / f"raw_{s['id']}", lib / f"tmp_{s['id']}.mp4"
    try:
        r = session.get(_source_url(session, s), timeout=300)
        r.raise_for_status()
        raw.write_bytes(r.content)
        (prepare_video if s["kind"] == "video" else prepare_photo)(raw, s["x"], tmp)
        tmp.rename(lib / f"scene_{s['id']}.mp4")
        (lib / ".new").write_text("1")
        log(f"  prepared scene {s['id']} ({s['kind']})")
    except Exception as e:  # noqa: BLE001  one bad scene must not stop the batch
        detail = str(e)[-300:] if isinstance(e, RuntimeError) else ""   # other errors may show the key
        log(f"  skip scene {s['id']}: {type(e).__name__} {detail}")
    finally:
        raw.unlink(missing_ok=True)
        tmp.unlink(missing_ok=True)


def load_scenes(lib, session, log):
    """Prepare any scene that is not in lib yet; return the usable ones in order."""
    lib = pathlib.Path(lib)
    lib.mkdir(parents=True, exist_ok=True)
    scenes = json.loads((ROOT / "scenes.json").read_text(encoding="utf-8"))["scenes"]
    todo = [s for s in scenes if not (lib / f"scene_{s['id']}.mp4").exists()]
    with ThreadPoolExecutor(3) as pool:
        list(pool.map(lambda s: _prepare(s, lib, session, log), todo))
    out = [{**s, "file": f"scene_{s['id']}.mp4"} for s in scenes
           if (lib / f"scene_{s['id']}.mp4").exists()]
    if not out:
        raise SystemExit("No scenes available")
    log(f"Scene library: {len(out)} scenes")
    return out


def contact_sheet(scenes, lib, path):
    cols, tw, th = 8, 216, 384
    sheet = Image.new("RGB", (cols * tw, math.ceil(len(scenes) / cols) * (th + 18)), "white")
    d = dw.ImageDraw.Draw(sheet)
    for i, s in enumerate(scenes):
        t = pathlib.Path(lib) / "t.png"
        _run(["ffmpeg", "-y", "-v", "error", "-ss", 2, "-i", pathlib.Path(lib) / s["file"],
              "-frames:v", 1, "-vf", f"scale={tw - 4}:{th - 4}", t])
        x, y = (i % cols) * tw, (i // cols) * (th + 18)
        sheet.paste(Image.open(t), (x + 2, y + 2))
        d.text((x + 4, y + th), f"{i}: {s['id']}", fill="black")
        t.unlink()
    sheet.save(path, quality=88)


def _tint(spr):
    """Warm white instead of pure white; the dark glow stays dark."""
    r, g, b, a = spr.split()
    return Image.merge("RGBA", [c.point(lambda v, k=k: v * k // 255) for c, k in zip((r, g, b), WARM)] + [a])


def _shade():
    """Soft dark cloud behind the word stack, so words stay readable over a bright window."""
    m = Image.new("L", (W // 8, H // 8), 0)
    cy = dw.Y_NEWEST - dw.GAP
    dw.ImageDraw.Draw(m).ellipse([c // 8 for c in (190, cy - 390, W - 190, cy + 390)], fill=SHADE)
    return m.filter(dw.ImageFilter.GaussianBlur(17)).resize((W, H), Image.BICUBIC)


def render(clip, scene, lib, items, wav, a_dur, out_path, handle, label, log):
    """Same timing rules as design_words.render: no silent lead-in, no fades."""
    trim = min(max(0.0, (items[0]["t"] - 0.2) if items else 0.0), 2.5)
    total = round(a_dur - trim + 0.6, 2)
    n = math.ceil(total * FPS)
    sprites = [_tint(dw.word_sprite(i["text"], i["kind"])) for i in items]
    starts = [i["t"] - trim for i in items]
    label_spr = _tint(dw._sprite(label, dw._font(dw.FONT_BOLD, 52), glow=8)) if label else None
    handle_spr = (dw._with_alpha(_tint(dw._sprite(handle, dw._font(dw.FONT_REG, 36), glow=6,
                                                  direction="ltr")), 0.7) if handle else None)
    shade = _shade()
    size = W * H * 3
    src = subprocess.Popen(["ffmpeg", "-v", "error", "-stream_loop", "-1", "-i",
                            str(pathlib.Path(lib) / scene["file"]), "-vf", "hqdn3d=3:2:8:8", "-frames:v", str(n),
                            "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], stdout=subprocess.PIPE)
    enc = subprocess.Popen(
        ["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
         "-r", str(FPS), "-i", "-", "-i", str(wav), "-filter_complex",
         f"[0:v]format=yuv420p[v];[1:a]atrim=start={trim:.3f},asetpts=PTS-STARTPTS,"
         f"loudnorm=I=-14:TP=-1.5:LRA=11,apad=whole_dur={total},afade=t=in:st=0:d=0.05,"
         f"afade=t=out:st={max(total - 0.5, 0)}:d=0.5[a]",
         "-map", "[v]", "-map", "[a]", "-t", str(total), "-c:v", "libx264", "-preset", "medium",
         "-crf", "22", "-r", str(FPS), "-c:a", "aac", "-b:a", "192k", "-ar", "48000",
         "-movflags", "+faststart", str(out_path)], stdin=subprocess.PIPE)
    k, t0 = -1, time.time()
    for f in range(n):
        buf = src.stdout.read(size)
        if len(buf) < size:
            raise SystemExit(f"scene {scene['id']} ended early at frame {f}")
        frame = Image.frombytes("RGB", (W, H), buf)
        frame.paste((0, 0, 0), (0, 0), shade)
        t = f / FPS
        while k + 1 < len(starts) and starts[k + 1] <= t:
            k += 1
        if k >= 0:
            p = dw._ease((t - starts[k]) / dw.ANIM)
            for j in range(max(0, k - dw.VISIBLE), k + 1):
                rel = k - j
                y = dw.Y_NEWEST - rel * dw.GAP + (1 - p) * dw.GAP * (1 if rel else 0.35)
                a = dw.ALPHA[rel - 1] + (dw.ALPHA[rel] - dw.ALPHA[rel - 1]) * p if rel else p
                if a > 0.01:
                    spr = dw._with_alpha(sprites[j], a)
                    frame.paste(spr, (int(W / 2 - spr.width / 2), int(y - spr.height / 2)), spr)
        for spr, y in ((label_spr, 210), (handle_spr, 1690)):
            if spr:
                frame.paste(spr, (int(W / 2 - spr.width / 2), y), spr)
        enc.stdin.write(frame.tobytes())
    enc.stdin.close()
    src.stdout.close()
    src.wait()
    if enc.wait():
        raise SystemExit("ffmpeg failed while encoding")
    log(f"  rendered {n} frames in {time.time() - t0:.0f}s")
    return total
