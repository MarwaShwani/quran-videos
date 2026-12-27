"""Build the recurring set of well-known passages in Islam Sobhi's voice.

Same 'painting + words' design as the daily videos. Islam Sobhi has no published word
timings, so words are force-aligned to his surah files (torchaudio MMS_FA). A passage in
the middle of a long surah is searched for in a window around its expected position,
with the neighbouring ayat as anchors.

usage: sobhi_set.py --id kursi --out out     (one clip of sobhi_set.json, all its versions)
       sobhi_set.py --manifest out --tag TAG (collect the clip json files into a manifest)
"""
import argparse
import json
import pathlib
import subprocess
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import build  # noqa: E402
import design_words as dw  # noqa: E402
import fix_sobhi as fs  # noqa: E402

SR = fs.SR
SPEC = json.loads((build.ROOT / "sobhi_set.json").read_text(encoding="utf-8"))
CONTEXT = 2        # neighbouring ayat aligned on each side as anchors
SHORT = 600        # surah files up to this long (s) are searched whole
MARGIN = 420       # search margin (s) around the expected place in longer files
PART_GAP = 0.6     # silence between two surahs of one clip
log = fs.log
_model = None


def surah_ayat(s):
    """Plain-letter length of every ayah, for estimating where a passage falls."""
    d = build.get_json(f"{dw.QURAN_API}/quran/verses/uthmani", {"chapter_number": s})
    return [len(fs.clean_ar(v["text_uthmani"]).replace(" ", "")) for v in d["verses"]]


def emissions(x, chunk=30.0, ctx=2.0):
    """MMS_FA log-probs for any length of audio: overlapping chunks, context frames dropped."""
    global _model
    import torch
    import torchaudio
    if _model is None:
        _model = torchaudio.pipelines.MMS_FA.get_model(with_star=True)
    hop = 320
    n, c = int(chunk * SR) // hop * hop, int(ctx * SR) // hop * hop
    out = []
    with torch.inference_mode():
        for a in range(0, len(x), n):
            lo, hi = max(0, a - c), min(len(x), a + n + c)
            if hi - lo < SR:
                break
            em, _ = _model(torch.from_numpy(x[lo:hi]).unsqueeze(0))
            i0 = (a - lo) // hop
            want = (min(a + n, len(x)) - a) // hop
            out.append(em[0, i0:i0 + want])
    return torch.cat(out).unsqueeze(0), hop / SR


def romanize(words, d):
    import uroman as ur
    u = ur.Uroman()
    res = []
    for w in words:
        r = u.romanize_string(fs.clean_ar(w), lcode="ara").lower().replace("’", "'")
        res.append("".join(c for c in r if c in d and c not in "*-|") or "a")
    return res


def align(x, words):
    import torch
    import torchaudio
    d = {c: i for i, c in enumerate(torchaudio.pipelines.MMS_FA.get_labels(star="*"))}
    toks = ["*"] + romanize(words, d) + ["*"]
    em, sec = emissions(x)
    tg = torch.tensor([[d[c] for w in toks for c in w]], dtype=torch.int32)
    ali, sc = torchaudio.functional.forced_align(em, tg, blank=0)
    spans = torchaudio.functional.merge_tokens(ali[0], sc[0].exp())
    out, i = [], 0
    for w in toks:
        ws = spans[i:i + len(w)]
        i += len(w)
        if w == "*":
            log(f"  star span {ws[0].start * sec:.2f}-{ws[-1].end * sec:.2f}")
            continue
        dur = sum(t.end - t.start for t in ws)
        out.append((ws[0].start * sec, ws[-1].end * sec,
                    float(sum(t.score * (t.end - t.start) for t in ws) / dur)))
    return out


def surah_audio(s, work):
    p = work / f"sobhi_{s:03d}.mp3"
    if not p.exists():
        build.download(fs.SOBHI.format(s), p, tries=4)
    return p


def locate(s, A, B, work):
    """[(ayah, words, [(start, end, score)])] for A..B in seconds of the surah file, + cut points."""
    x = fs.load_f32(surah_audio(s, work))
    total = len(x) / SR
    lens = surah_ayat(s)
    first, last = max(1, A - CONTEXT), min(len(lens), B + CONTEXT)
    t0, t1 = 0.0, total
    if total > SHORT:
        cum = np.cumsum([0] + lens) / sum(lens) * total
        t0, t1 = max(0.0, cum[first - 1] - MARGIN), min(total, cum[last] + MARGIN)
    log(f"surah {s}: file {total:.1f}s, searching {t0:.1f}-{t1:.1f} for ayat {first}-{last}")
    ayat = [(a, dw.ayah_words(build.get_json, s, a)) for a in range(first, last + 1)]
    seg = x[int(t0 * SR):int(t1 * SR)]
    ali = align(seg, [w for _, ws in ayat for w in ws])
    k, rows = 0, []
    for a, ws in ayat:
        rows.append((a, ws, [(st + t0, en + t0, sc) for st, en, sc in ali[k:k + len(ws)]]))
        k += len(ws)
        for w, (st, en, sc) in zip(ws, rows[-1][2]):
            log(f"{s}:{a} {st:8.2f} {en:8.2f} {sc:.2f} {w}{'  <-- check' if sc < 0.25 or en - st > 4 else ''}")
    keep = [r for r in rows if A <= r[0] <= B]
    before = [r for r in rows if r[0] < A]
    after = [r for r in rows if r[0] > B]
    scores = [t[2] for r in keep for t in r[2]]
    log(f"mean score {np.mean(scores):.2f}, below 0.25: {sum(v < 0.25 for v in scores)}/{len(scores)}")
    if np.mean(scores) < 0.4:
        raise SystemExit("alignment too weak, refusing to build")
    c0 = max(0.0, keep[0][2][0][0] - 0.15)
    if before:
        c0 = max(c0, before[-1][2][-1][1] + 0.02)
    end = keep[-1][2][-1][1]
    c1 = t0 + fs.speech_end(seg, end - t0)
    if after:
        c1 = min(c1, max(end, after[0][2][0][0] - 0.05))
    log(f"cut {c0:.2f} -> {c1:.2f}")
    return keep, c0, min(c1, total)


def assemble(clip, work):
    """One wav for the whole clip + its timed text items."""
    pieces, items, words, t = [], [], [], 0.0

    def cut(src, a, b, gain, pad):
        p = work / f"piece_{len(pieces):02d}.wav"
        fade = min(0.3, (b - a) / 4)
        subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(src), "-af",
                        f"atrim={a}:{b},asetpts=PTS-STARTPTS,volume={gain}dB,"
                        f"afade=t=out:st={b - a - fade}:d={fade},apad=pad_dur={pad}",
                        "-ar", "48000", "-ac", "2", str(p)], check=True)
        pieces.append(p)
        return build.duration(p)

    n = len(clip["parts"])
    for i, (s, A, B) in enumerate(clip["parts"]):
        rows, c0, c1 = locate(s, A, B, work)
        if A == 1 and s not in (1, 9):
            for w, bt in zip(dw.ayah_words(build.get_json, 1, 1), fs.BAS_WORDS):
                items.append({"text": w, "t": t + bt - fs.BAS_START, "kind": "word"})
            t += cut(surah_audio(1, work), fs.BAS_START, fs.BAS_END, fs.BAS_GAIN_DB, 0.15)
        for a, ws, al in rows:
            for w, (st, en, sc) in zip(ws, al):
                items.append({"text": w, "t": t + st - c0, "kind": "word"})
                words.append({"surah": s, "ayah": a, "word": w, "t": round(t + st - c0, 3),
                              "score": round(sc, 3)})
            items.append({"text": "۝" + str(a).translate(dw.AR_DIGITS), "t": t + al[-1][1] - c0,
                          "kind": "marker"})
        t += cut(surah_audio(s, work), c0, c1, 0, PART_GAP if i < n - 1 else 0)
    for a, b in zip(items, items[1:]):
        if b["t"] <= a["t"]:
            b["t"] = a["t"] + 0.05
    lst = work / "pieces.txt"
    lst.write_text("".join(f"file '{p}'\n" for p in pieces))
    wav = work / "audio.wav"
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "concat", "-safe", "0", "-i", str(lst),
                    "-c", "copy", str(wav)], check=True)
    return wav, items, words


def caption(clip, v):
    tags = list(SPEC["hashtag_sets"][v % len(SPEC["hashtag_sets"])])
    tags.insert(1, clip["tag"])
    return (f"{clip['hook']}\n{clip['place']} — بصوت {SPEC['reciter']}\n\n"
            f"شاركها لعلها تكون صدقة جارية لك ولوالديك\n\n{' '.join(tags)}")


def build_clip(cid, out, lib):
    clip = next(c for c in SPEC["clips"] if c["id"] == cid)
    work = out / "work"
    work.mkdir(parents=True, exist_ok=True)
    wav, items, words = assemble(clip, work)
    a_dur = build.duration(wav)
    library = {p["title"]: p for p in dw.load_paintings(lib, build.session, log)}
    entries = []
    for v, title in enumerate(clip["paintings"]):
        name = f"sobhi_{cid}_v{v + 1}.mp4"
        log("painting:", title)
        secs = dw.render(clip, library[title], lib, [dict(i) for i in items], wav, a_dur, out / name,
                         build.CONFIG["overlay"]["handle"], clip["hook"], log)
        entries.append({"id": cid, "version": v + 1, "file": name, "parts": clip["parts"],
                        "hook": clip["hook"], "seconds": secs, "painting": title,
                        "caption": caption(clip, v)})
    (out / f"clip_{cid}.json").write_text(json.dumps({"entries": entries, "words": words},
                                                     ensure_ascii=False, indent=1), encoding="utf-8")


def manifest(out, tag, repo):
    order = [c["id"] for c in SPEC["clips"]]
    ent = []
    for cid in order:
        ent += json.loads((out / f"clip_{cid}.json").read_text(encoding="utf-8"))["entries"]
    ent.sort(key=lambda e: (e["version"], order.index(e["id"])))
    for e in ent:
        e["url"] = f"https://github.com/{repo}/releases/download/{tag}/{e['file']}"
    (out / "sobhi-set.json").write_text(json.dumps({"tag": tag, "clips": ent}, ensure_ascii=False,
                                                   indent=1), encoding="utf-8")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--id")
    ap.add_argument("--out", default="out")
    ap.add_argument("--library", default="paintings")
    ap.add_argument("--manifest", action="store_true")
    ap.add_argument("--tag", default="")
    ap.add_argument("--repo", default="MarwaShwani/quran-videos")
    a = ap.parse_args()
    o = pathlib.Path(a.out).resolve()
    if a.manifest:
        manifest(o, a.tag, a.repo)
    else:
        build_clip(a.id, o, pathlib.Path(a.library).resolve())
