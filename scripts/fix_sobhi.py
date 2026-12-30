"""Re-make one clip with Islam Sobhi's recitation (for a TikTok post that went out muted).

Islam Sobhi has no published word timings, so the words are force-aligned to his
surah file with torchaudio's MMS_FA model (CTC forced alignment on uroman text).
The video uses the same 'painting + words' design as the normal build.

usage: fix_sobhi.py --surah 18 --from 1 --to 5 --label "بداية سورة الكهف"
                    --painting "File:...jpg" --library paintings --out out
"""
import argparse
import json
import pathlib
import re
import subprocess
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import build  # noqa: E402
import design_words as dw  # noqa: E402

SOBHI = "https://cdn.mp3quran.net/audio/islam-sobhi/r1/{:03d}.mp3"
# Surahs missing from his mp3quran set, tried in order on sites that carry his recitation.
SOBHI_OTHER = {65: ["https://media.way2quran.com/islam-sobhi/hafs-an-asim/065.mp3",
                    "https://portalquran.com/file/islam/065.mp3"]}
# Basmala cut from Sobhi's Al-Fatiha file (his surah files start without it).
BAS_START, BAS_END, BAS_GAIN_DB = 6.72, 12.10, -3.5
BAS_WORDS = [6.87, 7.32, 7.92, 9.10]
SR = 16000


def log(*a):
    print(*a, flush=True)


def load_f32(path):
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-ac", "1", "-ar", str(SR),
                          "-f", "f32le", "-"], capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.float32).copy()


def clean_ar(w):
    """Plain Arabic letters for romanization: drop Quranic annotation marks and
    harakat, map wasla/dagger alef to plain alef."""
    w = w.replace("\u0671", "\u0627").replace("\u0670", "\u0627")
    w = re.sub(r"[\u0610-\u061A\u064B-\u065F\u06D6-\u06ED\u0640]", "", w)
    return w


def align(x, words, window_s):
    """Return [(start_s, end_s, score)] per word, aligning words to the start of x."""
    import torch
    import torchaudio
    import uroman as ur

    bundle = torchaudio.pipelines.MMS_FA
    model = bundle.get_model(with_star=True)
    labels = bundle.get_labels(star="*")
    d = {c: i for i, c in enumerate(labels)}
    u = ur.Uroman()
    toks = []
    for w in words:
        w = clean_ar(w)
        r = u.romanize_string(w, lcode="ara").lower().replace("’", "'")
        r = "".join(c for c in r if c in d and c not in ("*", "-", "|"))
        if not r:
            r = "a"
        toks.append(r)
    log("romanized:", " ".join(toks))
    seg = torch.from_numpy(x[: int(window_s * SR)]).unsqueeze(0)
    with torch.inference_mode():
        em, _ = model(seg)
    transcript = ["*"] + toks + ["*"]
    targets = torch.tensor([[d[c] for w in transcript for c in w]], dtype=torch.int32)
    ali, scores = torchaudio.functional.forced_align(em, targets, blank=0)
    ali, scores = ali[0], scores[0].exp()
    spans = torchaudio.functional.merge_tokens(ali, scores)
    ratio = seg.shape[1] / em.shape[1] / SR
    out, i = [], 0
    for w in transcript:
        ws = spans[i:i + len(w)]
        i += len(w)
        if w == "*":
            log(f"  star span {ws[0].start * ratio:.2f}-{ws[-1].end * ratio:.2f}")
            continue
        s = ws[0].start * ratio
        e = ws[-1].end * ratio
        sc = float(sum(t.score * (t.end - t.start) for t in ws) / sum(t.end - t.start for t in ws))
        out.append((round(s, 3), round(e, 3), round(sc, 3)))
    return out


def speech_end(x, t, max_extra=0.9):
    """First moment after t where the voice has dropped to near silence for 0.15 s."""
    hop = 160
    n = len(x) // hop
    db = 20 * np.log10(np.sqrt((x[: n * hop].reshape(n, hop) ** 2).mean(1)) + 1e-9)
    pk = np.percentile(db, 99)
    i0 = int(t * 100)
    for i in range(i0, min(n - 15, i0 + int(max_extra * 100))):
        if (db[i:i + 15] < pk - 35).all():
            return i / 100
    return t + max_extra


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--surah", type=int, required=True)
    ap.add_argument("--from", dest="a", type=int, required=True)
    ap.add_argument("--to", dest="b", type=int, required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--painting", default="")
    ap.add_argument("--library", default="paintings")
    ap.add_argument("--out", default="out")
    ap.add_argument("--no-basmala", action="store_true")
    args = ap.parse_args()
    out = pathlib.Path(args.out).resolve()
    work = out / "work"
    work.mkdir(parents=True, exist_ok=True)
    s, A, B = args.surah, args.a, args.b

    # audio
    for n in {1, s}:
        p = work / f"sobhi_{n:03d}.mp3"
        if not p.exists():
            urls = SOBHI_OTHER.get(n) or [SOBHI.format(n)]
            for i, url in enumerate(urls):
                try:
                    build.download(url, p, tries=3)
                    log(f"surah {n} audio from {url}")
                    break
                except Exception as e:  # noqa: BLE001
                    log(f"  {url} failed: {e}")
                    if i == len(urls) - 1:
                        raise
    x = load_f32(work / f"sobhi_{s:03d}.mp3")
    log(f"surah file {len(x) / SR:.1f}s")
    # words
    # Align from ayah 1 even when the clip starts later: he has no ayah timings, and the
    # aligner needs the text of everything it hears before the clip.
    ayahs = [(a, dw.ayah_words(build.get_json, s, a)) for a in range(1, B + 1)]
    words = [w for _, ws in ayahs for w in ws]
    est = min(len(x) / SR, 40 + 2.2 * len(words))
    ali = align(x, words, est)
    k = 0
    per_ayah = []
    for a, ws in ayahs:
        per_ayah.append((a, ws, ali[k:k + len(ws)]))
        k += len(ws)
    for a, ws, al in per_ayah:
        for w, (st, en, sc) in zip(ws, al):
            flag = "  <-- check" if sc < 0.25 or en - st > 3.0 else ""
            log(f"{s}:{a} {st:7.2f} {en:7.2f} {sc:.2f} {w}{flag}")
    skipped = [p for p in per_ayah if p[0] < A]
    per_ayah = [p for p in per_ayah if p[0] >= A]
    last_end = per_ayah[-1][2][-1][1]
    cut_end = speech_end(x, last_end)
    first = max(0.0, per_ayah[0][2][0][0] - 0.15)
    if skipped:  # never start inside the last word of the ayah before the clip
        first = max(first, skipped[-1][2][-1][1] + 0.02)
    log(f"recitation {first:.2f} -> {cut_end:.2f}")

    # assemble audio: basmala + ayat
    wav = work / "audio.wav"
    bas_len = 0.0
    items = []
    if A == 1 and not args.no_basmala and s not in (1, 9):
        bas_len = BAS_END - BAS_START + 0.15
        fc = (f"[0:a]atrim={BAS_START}:{BAS_END},asetpts=PTS-STARTPTS,volume={BAS_GAIN_DB}dB,"
              f"afade=t=out:st={BAS_END - BAS_START - 0.35}:d=0.35,apad=pad_dur=0.15[b];"
              f"[1:a]atrim={first}:{cut_end},asetpts=PTS-STARTPTS,"
              f"afade=t=out:st={cut_end - first - 0.25}:d=0.25[q];[b][q]concat=n=2:v=0:a=1[a]")
        subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(work / "sobhi_001.mp3"),
                        "-i", str(work / f"sobhi_{s:03d}.mp3"), "-filter_complex", fc,
                        "-map", "[a]", "-ar", "48000", "-ac", "2", str(wav)], check=True)
        for w, t in zip(dw.ayah_words(build.get_json, 1, 1), BAS_WORDS):
            items.append({"text": w, "t": t - BAS_START, "kind": "word"})
    else:
        subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(work / f"sobhi_{s:03d}.mp3"),
                        "-af", f"atrim={first}:{cut_end},asetpts=PTS-STARTPTS,"
                               f"afade=t=out:st={cut_end - first - 0.25}:d=0.25",
                        "-ar", "48000", "-ac", "2", str(wav)], check=True)
    off = bas_len - first
    for a, ws, al in per_ayah:
        for w, (st, en, sc) in zip(ws, al):
            items.append({"text": w, "t": st + off, "kind": "word"})
        items.append({"text": "۝" + str(a).translate(dw.AR_DIGITS), "t": al[-1][1] + off,
                      "kind": "marker"})
    for i in range(1, len(items)):
        if items[i]["t"] <= items[i - 1]["t"]:
            items[i]["t"] = items[i - 1]["t"] + 0.05
    a_dur = build.duration(wav)

    # painting + render
    lib = pathlib.Path(args.library).resolve()
    if args.painting.startswith("scene:"):      # window-light design
        import design_scenes as design
        sid = args.painting.split(":", 1)[1].strip()
        painting = next(s for s in design.load_scenes(lib, build.session, log) if str(s["id"]) == sid)
        log("scene:", sid)
    else:
        design = dw
        library = dw.load_paintings(lib, build.session, log)
        pick = [p for p in library if args.painting and args.painting in p["title"]]
        painting = pick[0] if pick else library[0]
        log("painting:", painting["title"])
    name = f"sobhi_{s:03d}_{A:03d}-{B:03d}.mp4"
    clip = {"surah_number": s, "from_ayah": A, "to_ayah": B}
    secs = design.render(clip, painting, lib, items, wav, a_dur, out / name,
                     build.CONFIG.get("overlay", {}).get("handle"), args.label, log)
    (out / "alignment.json").write_text(json.dumps(
        {"file": name, "seconds": secs, "items": items,
         "words": [{"ayah": a, "word": w, "start": st, "end": en, "score": sc}
                   for a, ws, al in per_ayah for w, (st, en, sc) in zip(ws, al)]},
        ensure_ascii=False, indent=1), encoding="utf-8")
    log("done", name, secs)


if __name__ == "__main__":
    main()
