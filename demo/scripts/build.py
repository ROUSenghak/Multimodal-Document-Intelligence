"""Build the demonstration video from the recording, the narration and a few slides (demo/README.md).

    FFMPEG=/path/to/ffmpeg .venv/bin/python demo/scripts/build.py [--draft]

Reads demo/output/recording (record.cjs) and demo/narration.json. Writes demo/output/visualdoc_demo.mp4,
demo/visualdoc_demo.srt, demo/narration.md and the README images in docs/assets/images. The narration sets the time: every shot starts at a word
of it. App footage plays at its recorded speed; waiting time is cut out, never shown as if it were faster.
Needs Pillow, numpy and the macOS Helvetica Neue font (DEMO_FONT overrides the path).
"""
from __future__ import annotations

import bisect
import functools
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

import speech

DEMO = Path(__file__).resolve().parents[1]
OUT, REC = DEMO / "output", DEMO / "output" / "recording"
IMAGES = DEMO.parent / "docs" / "assets" / "images"
W, H, BAND, FPS = 1920, 1080, 80, 30  # the picture is W x (H - BAND); subtitles have the band to themselves
VIEW = H - BAND
INK, MUTED, LINE, ACCENT, BASE, TINT = "#0F172A", "#475569", "#DCE3EE", "#1D4ED8", "#94A3B8", "#F1F5FB"
FONT = os.environ.get("DEMO_FONT", "/System/Library/Fonts/HelveticaNeue.ttc")
FACE = {"regular": 0, "bold": 1, "medium": 10}
REPOSITORY = "github.com/ROUSenghak/Multimodal-Document-Intelligence"


@functools.cache
def font(size: int, face: str = "regular") -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(FONT, size, index=FACE[face] if FONT.endswith("Neue.ttc") else 0)


# --- slides -----------------------------------------------------------------------------------------------------


def canvas(title: str, subtitle: str = "") -> tuple[Image.Image, ImageDraw.ImageDraw]:
    image = Image.new("RGB", (W, VIEW), "white")
    draw = ImageDraw.Draw(image)
    draw.text((150, 120), title, font=font(58, "bold"), fill=INK)
    draw.text((150, 206), subtitle, font=font(32), fill=MUTED)
    return image, draw


def bars(draw: ImageDraw.ImageDraw, y: int, rows: list[tuple[str, float, str, str]], scale: float, *, x: int = 150,
         label: int = 340, thick: int = 56, gap: int = 34) -> None:
    """Horizontal bars from one baseline, each labelled with its name and value."""
    top = y
    for name, value, shown, colour in rows:
        length = round(value * scale)
        draw.text((x, y + thick / 2), name, font=font(32, "medium"), fill=INK, anchor="lm")
        draw.rounded_rectangle((x + label, y, x + label + length, y + thick), 6, fill=colour)
        draw.rectangle((x + label, y, x + label + 8, y + thick), fill=colour)  # square at the baseline
        draw.text((x + label + length + 20, y + thick / 2), shown, font=font(36, "bold"), fill=INK, anchor="lm")
        y += thick + gap
    draw.line((x + label, top - 16, x + label, y - gap + 16), fill=MUTED, width=2)


def slide_how() -> Image.Image:
    image, draw = canvas("How it works")
    steps = [("Financial PDF", "Text and scanned pages"), ("Retrieve\nrelevant pages", "Visual or keyword search"),
             ("Read text\nand visuals", "A vision-language model sees the page images"),
             ("Check\nevidence", "Quotes are looked up on the page"), ("Answer\nwith citations", "Each source opens in the report")]
    width, gap, top, bottom = 276, 60, 330, 640
    for i, (title, body) in enumerate(steps):
        x = 150 + i * (width + gap)
        strong = i in (1, 2, 3)
        draw.rounded_rectangle((x, top, x + width, bottom), 16, fill=TINT if strong else "white",
                               outline=ACCENT if strong else LINE, width=3)
        draw.multiline_text((x + 26, top + 30), title, font=font(32, "bold"), fill=INK, spacing=10)
        y = top + 150
        for line in wrap(draw, body, font(27), width - 48):
            draw.text((x + 26, y), line, font=font(27), fill=MUTED)
            y += 38
        if i:
            mid = (top + bottom) // 2
            draw.line((x - gap + 10, mid, x - 24, mid), fill=MUTED, width=4)
            draw.polygon([(x - 10, mid), (x - 28, mid - 11), (x - 28, mid + 11)], fill=MUTED)
    # Deep analysis repeats search and reading
    left, right, low = 150 + (width + gap) + width // 2, 150 + 2 * (width + gap) + width // 2, bottom + 70
    draw.line([(right, bottom + 4), (right, low), (left, low), (left, bottom + 18)], fill=ACCENT, width=4, joint="curve")
    draw.polygon([(left, bottom + 6), (left - 11, bottom + 24), (left + 11, bottom + 24)], fill=ACCENT)
    draw.text((left, low + 22), "Deep analysis can search again, open more pages and use a calculator",
              font=font(31, "medium"), fill=ACCENT)
    notes(draw, ["The demonstration was recorded on a laptop with keyword search. Waiting time is shortened.",
                 "The results that follow used visual search on a GPU."])
    return image


def slide_retrieval() -> Image.Image:
    image, draw = canvas("Visual search gives more correct answers",
                         "Answer accuracy on a public benchmark of mixed document types, same reading model")
    bars(draw, 350, [("Keyword search", 208 / 674, "30.9%", BASE), ("Visual search", 288 / 674, "42.7%", ACCENT)], 2500)
    draw.text((150, 590), "+11.9 points", font=font(64, "bold"), fill=ACCENT)
    notes(draw, ["Retrieval evaluated on 674 benchmark questions (MMLongBench-Doc), not only on financial reports.",
                 "On its 77 financial-report questions, the gain was small: +2.6 points."])
    return image


def slide_deep() -> Image.Image:
    image, draw = canvas("Deep analysis is more accurate, but slower",
                         "Questions about financial reports, both modes with visual search")
    draw.text((150, 300), "Correct answers out of 60", font=font(30, "medium"), fill=MUTED)
    bars(draw, 364, [("Quick answer", 29, "29", BASE), ("Deep analysis", 42, "42", ACCENT)], 24, thick=50, gap=26)
    draw.text((150, 550), "Median time per question", font=font(30, "medium"), fill=MUTED)
    bars(draw, 614, [("Quick answer", 1.79, "1.79 s", BASE), ("Deep analysis", 5.13, "5.13 s", ACCENT)], 196,
         thick=50, gap=26)
    notes(draw, ["Evaluated separately on 60 internally AI-generated questions across five unseen financial reports."])
    return image


def slide_limit() -> Image.Image:
    image, draw = canvas("Still hard: evidence spread across pages",
                         "Accuracy on the public benchmark (MMLongBench-Doc), by number of pages the answer needs")
    bars(draw, 350, [("1 page", 209 / 384, "54%", ACCENT), ("2 or 3 pages", 69 / 220, "31%", ACCENT),
                     ("4 or more", 8 / 62, "13%", ACCENT)], 2000)
    return image


def slide_end() -> Image.Image:
    image = Image.new("RGB", (W, VIEW), "white")
    draw = ImageDraw.Draw(image)
    mark(draw, 890, 218, 2.6)
    for y, text, f, colour in ((400, "VisualDoc", font(96, "bold"), INK),
                               (500, "Financial document intelligence with verifiable answers", font(40), MUTED),
                               (650, "Senghak ROU", font(38, "medium"), INK), (706, "ENSAE Paris", font(34), MUTED),
                               (800, REPOSITORY, font(34, "medium"), ACCENT)):
        draw.text((W / 2, y), text, font=f, fill=colour, anchor="mm")
    return image


def thumbnail() -> Image.Image:
    """1280 x 720: the name, the promise and the real application."""
    app = Image.open(REC / "visualdoc_deep_analysis.png").convert("RGB")
    image = Image.new("RGB", (2560, 1440), TINT)
    draw = ImageDraw.Draw(image)
    mark(draw, 108, 112, 2.5)
    draw.text((250, 92), "VisualDoc", font=font(128, "bold"), fill=INK)
    draw.text((130, 268), "Ask a financial report. Check the answer on the page.", font=font(66), fill=MUTED)
    app = app.resize((2300, round(app.height * 2300 / app.width)), Image.LANCZOS)
    draw.rounded_rectangle((126, 416, 2434, 1440 + 40), 22, outline=LINE, width=4)
    image.paste(app.crop((0, 40, 2300, 1064)), (130, 420))
    return image.resize((1280, 720), Image.LANCZOS)


def mark(draw: ImageDraw.ImageDraw, x: int, y: int, k: float) -> None:
    """The page-and-highlight mark of the application."""
    p = lambda a, b: (x + a * k * 2, y + b * k * 2)
    draw.line([p(4.5, 2.5), p(14.5, 2.5), p(19.5, 7.5), p(19.5, 21.5), p(4.5, 21.5), p(4.5, 2.5)], fill=INK, width=7,
              joint="curve")
    draw.rectangle((*p(7.5, 11), *p(16.5, 14.2)), fill="#60A5FA")
    draw.line((*p(7.5, 8), *p(12.5, 8)), fill=INK, width=7)
    draw.line((*p(7.5, 17.4), *p(14.5, 17.4)), fill=INK, width=7)


def notes(draw: ImageDraw.ImageDraw, lines: list[str]) -> None:
    for i, line in enumerate(lines):
        draw.text((150, 860 + 42 * (i - len(lines) + 1)), line, font=font(28), fill=MUTED)


def wrap(draw: ImageDraw.ImageDraw, text: str, f: ImageFont.FreeTypeFont, width: int) -> list[str]:
    lines = [""]
    for word in text.split():
        trial = f"{lines[-1]} {word}".strip()
        if draw.textlength(trial, font=f) <= width:
            lines[-1] = trial
        else:
            lines.append(word)
    return lines


# --- timeline ---------------------------------------------------------------------------------------------------


class Narration:
    """The passages placed on the video's clock, with the time of every word."""

    def __init__(self, story: dict):
        pcm, words = speech.narrate(story, OUT / "speech")
        samples = np.frombuffer(pcm, np.int16)
        self.words: dict[str, list[dict]] = {}
        parts, t, k = [], 0.3, 0
        parts.append(np.zeros(round(t * speech.RATE), np.int16))
        for passage in story["passages"]:
            n = len(passage["text"].split())
            own, k = words[k:k + n], k + n
            before = words[k - n - 1]["end"] if k > n else 0.0
            after = words[k]["start"] if k < len(words) else own[-1]["end"] + 0.36
            start, end = max((before + own[0]["start"]) / 2, own[0]["start"] - 0.15), min((own[-1]["end"] + after) / 2,
                                                                                          own[-1]["end"] + 0.35)
            clip = samples[round(start * speech.RATE):round(end * speech.RATE)].astype(np.float32)
            ramp = np.linspace(0, 1, 360)  # 15 ms, so that joins do not click
            clip[:360] *= ramp
            clip[-360:] *= ramp[::-1]
            self.words[passage["id"]] = [{**w, "start": w["start"] - start + t, "end": w["end"] - start + t} for w in own]
            silence = round(passage["gap"] * speech.RATE)
            parts += [clip.astype(np.int16), np.zeros(silence, np.int16)]
            t += (len(clip) + silence) / speech.RATE
        self.length = t
        self.pcm = np.concatenate(parts).tobytes()

    def at(self, passage: str, phrase: str = "") -> float:
        """When a phrase of a passage is spoken (its first word); the passage's start without one."""
        words = self.words[passage]
        target = phrase.split()
        for i in range(len(words) - len(target) + 1):
            if [w["word"].strip(",.") for w in words[i:i + len(target)]] == target:
                return words[i]["start"]
        raise ValueError(f"{phrase!r} is not in passage {passage!r}")


def view(x: float, y: float, w: float) -> tuple[float, float, float]:
    """A camera framing in the app's CSS pixels: left, top, width (the height follows the picture's shape)."""
    return x, y, w


FULL, ASKING, ANSWER = view(0, 0, 1440), view(0, 310, 845), view(0, 95, 845)


def storyboard(n: Narration) -> tuple[list[tuple], list[tuple]]:
    """Shots: (video time, 'app', event, seconds after it) or (video time, 'slide', name). Camera: (time, framing)."""
    deep_end = n.words["deep"][-1]["end"]
    shots = [
        (0.0, "app", "open", 0.0),
        (n.at("quick") - 0.2, "app", "collapse", 0.0),
        (n.at("quick", "ask") - 0.6, "app", "q1.type", -0.5),
        (n.at("quick", "We get") - 0.6, "app", "q1.answer", -0.9),
        (n.at("quick", "one click") - 0.1, "app", "q1.cite", 0.0),
        (n.at("followup") - 0.4, "app", "q2.sent", -1.5),
        (n.at("followup", "And because") - 0.5, "app", "q3.sent", -1.2),
        (n.at("deep") - 0.2, "app", "q4.mode", 0.0),
        (n.at("deep", "Here") - 0.1, "app", "q4.type", -0.1),
        (n.at("deep", "It finds") - 0.6, "app", "q4.answer", -1.0),
        (n.at("deep", "on different") - 0.5, "app", "q4.cite", 0.1),
        (n.at("deep", "along") - 0.3, "app", "q4.cite2", 0.2),
        (deep_end + 0.3, "app", "q4.evidence", 1.2),
        (n.at("missing") - 0.6, "app", "q5.sent", -1.6),
        (n.at("how") - 0.5, "slide", "how"),
        (n.at("results") - 0.4, "slide", "retrieval"),
        (n.at("results", "Then") - 0.5, "slide", "deep"),
        (n.at("close") - 0.5, "slide", "limit"),
        (n.at("close", "And") - 0.45, "slide", "end"),
    ]
    camera = [
        (0.0, view(740, 60, 700)), (n.at("intro", "or is") - 0.6, FULL),
        (n.at("quick", "ask") - 0.4, ASKING), (n.at("quick", "We get") - 1.0, ANSWER),
        (n.at("quick", "one click") + 0.9, view(640, 90, 800)),
        (n.at("followup") - 0.5, ASKING),
        (n.at("followup", "it can") - 0.2, view(690, 90, 750)),
        (n.at("deep") - 0.6, ASKING),
        (n.at("deep", "It finds") - 0.4, FULL),
        (n.at("deep", "uses") - 0.3, view(0, 264, 718)),
        (deep_end + 0.1, ANSWER),
        (n.at("missing") - 0.6, ASKING),
    ]
    return shots, camera


def ease(p: float) -> float:
    p = min(max(p, 0.0), 1.0)
    return p * p * (3 - 2 * p)


def framing(camera: list[tuple], t: float, seconds: float = 1.1) -> tuple[float, float, float]:
    i = bisect.bisect_right([c[0] for c in camera], t) - 1
    now = camera[i][1]
    if i == 0:
        return now
    before, p = camera[i - 1][1], ease((t - camera[i][0]) / seconds)
    return tuple(a + (b - a) * p for a, b in zip(before, now))


class Footage:
    def __init__(self):
        record = json.loads((REC / "events.json").read_text())
        self.events = {e["id"]: e["t"] for e in record["events"]}
        self.scale, self.frames = record["scale"], json.loads((REC / "frames.json").read_text())
        self.times = [f["t"] for f in self.frames]

    def index(self, event: str, after: float) -> int:
        return max(bisect.bisect_right(self.times, self.events[event] + after) - 1, 0)

    @functools.lru_cache(maxsize=4)
    def image(self, index: int) -> Image.Image:
        return Image.open(REC / "frames" / self.frames[index]["name"]).convert("RGB")

    @functools.lru_cache(maxsize=4)
    def picture(self, index: int, frame: tuple[float, float, float]) -> Image.Image:
        x, y, w = frame
        h = w * VIEW / W
        image = self.image(index)
        x, y = min(max(x, 0), image.width / self.scale - w), min(max(y, 0), image.height / self.scale - h)
        box = tuple(v * self.scale for v in (x, y, x + w, y + h))
        return image.resize((W, VIEW), Image.LANCZOS, box=box)


SLIDES = {"how": slide_how, "retrieval": slide_retrieval, "deep": slide_deep, "limit": slide_limit, "end": slide_end}


# --- subtitles --------------------------------------------------------------------------------------------------


def cues(n: Narration, limit: int = 64) -> list[tuple[float, float, str]]:
    """One line each, cut at sentences, then near the middle of a long one, at a comma where there is one."""
    out = []
    for words in n.words.values():
        groups, current = [], []
        for word in words:
            current.append(word)
            if word["word"][-1] in ".?!":
                groups.append(current)
                current = []
        groups += [current] if current else []
        text = lambda g: " ".join(w["word"] for w in g)
        while any(len(text(g)) > limit for g in groups):
            i = next(i for i, g in enumerate(groups) if len(text(g)) > limit)
            g, middle = groups[i], len(text(groups[i])) / 2
            cut = min(range(1, len(g)), key=lambda c: abs(len(text(g[:c])) - middle) - (30 if g[c - 1]["word"][-1] == "," else 0))
            groups[i:i + 1] = [g[:cut], g[cut:]]
        out += [(g[0]["start"], g[-1]["end"], text(g)) for g in groups]
    # hold each line until the next one, or briefly after the last word
    ends = [min(end + 0.6, after) for (_, end, _), after in zip(out, [c[0] for c in out[1:]] + [n.length])]
    return [(start, end, text) for (start, _, text), end in zip(out, ends)]


def stamp(seconds: float) -> str:
    ms = round(seconds * 1000)
    return f"{ms // 3_600_000:02d}:{ms // 60_000 % 60:02d}:{ms // 1000 % 60:02d},{ms % 1000:03d}"


@functools.lru_cache(maxsize=2)
def band(text: str) -> Image.Image:
    image = Image.new("RGB", (W, BAND), "white")
    draw = ImageDraw.Draw(image)
    draw.line((0, 0, W, 0), fill=LINE, width=2)
    draw.text((W / 2, BAND / 2 + 1), text, font=font(36, "medium"), fill=INK, anchor="mm")
    return image


# --- render -----------------------------------------------------------------------------------------------------


def ffmpeg() -> str:
    found = os.environ.get("FFMPEG") or shutil.which("ffmpeg")
    if not found:
        sys.exit("No ffmpeg: set FFMPEG or install it")
    return found


def main() -> None:
    draft = "--draft" in sys.argv
    story = json.loads((DEMO / "narration.json").read_text())
    n, footage = Narration(story), Footage()
    shots, camera = storyboard(n)
    assert [s[0] for s in shots] == sorted(s[0] for s in shots), "shots out of order"
    assert [c[0] for c in camera] == sorted(c[0] for c in camera), "camera moves out of order"
    slides = {name: draw() for name, draw in SLIDES.items()}
    subtitles = cues(n)
    starts, lines = [s[0] for s in shots], [c[0] for c in subtitles]

    def picture(i: int, t: float) -> Image.Image:
        """Shot i at video time t: the recording at its own speed, held where the next shot of it starts."""
        start, kind, name, *after = shots[i]
        if kind == "slide":
            return slides[name]
        following = next((footage.index(s[2], s[3]) for s in shots[i + 1:] if s[1] == "app"), len(footage.times) - 1)
        return footage.picture(min(footage.index(name, after[0] + t - start), following), framing(camera, t))

    audio = OUT / "narration.pcm"
    audio.write_bytes(n.pcm)
    target = OUT / ("draft.mp4" if draft else "visualdoc_demo.mp4")
    encoder = subprocess.Popen(
        [ffmpeg(), "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
         "-f", "s16le", "-ar", str(speech.RATE), "-ac", "1", "-i", str(audio),
         "-c:v", "libx264", "-preset", "ultrafast" if draft else "slow", "-crf", "26" if draft else "18",
         "-pix_fmt", "yuv420p", "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
         "-vf", "scale=out_color_matrix=bt709:out_range=tv",
         "-af", "highpass=f=60,loudnorm=I=-16:TP=-1.5:LRA=11,aresample=48000", "-c:a", "aac", "-b:a", "192k", "-ac", "2",
         "-metadata", "title=VisualDoc", "-movflags", "+faststart", "-shortest", str(target)], stdin=subprocess.PIPE)
    total = round(n.length * FPS)
    for f in range(total):
        t = f / FPS
        i = bisect.bisect_right(starts, t) - 1
        image = picture(i, t)
        fade = 0.35 if "slide" in (shots[i][1], shots[i - 1][1]) else 0.18  # short dissolve over a cut in the recording
        if i and t - starts[i] < fade:
            image = Image.blend(picture(i - 1, t), image, ease((t - starts[i]) / fade))
        frame = Image.new("RGB", (W, H), "white")
        frame.paste(image, (0, 0))
        c = bisect.bisect_right(lines, t) - 1
        frame.paste(band(subtitles[c][2] if c >= 0 and t < subtitles[c][1] else ""), (0, VIEW))
        encoder.stdin.write(frame.tobytes())
    encoder.stdin.close()
    if encoder.wait():
        sys.exit("ffmpeg failed")
    audio.unlink()
    if not draft:
        IMAGES.mkdir(parents=True, exist_ok=True)
        for name in ("visualdoc_interface", "visualdoc_citations", "visualdoc_deep_analysis"):
            shot = Image.open(REC / f"{name}.png").convert("RGB")
            shot.resize((1920, round(shot.height * 1920 / shot.width)), Image.LANCZOS).save(
                IMAGES / f"{name}.png", optimize=True)
        thumbnail().save(IMAGES / "visualdoc_thumbnail.png", optimize=True)
        (DEMO / "visualdoc_demo.srt").write_text("\n".join(
            f"{k}\n{stamp(a)} --> {stamp(b)}\n{text}\n" for k, (a, b, text) in enumerate(subtitles, 1)))
        script = "\n\n".join(f"**{stamp(n.words[p['id']][0]['start'])[3:8]}** {p['text']}" for p in story["passages"])
        tts = story["tts"]
        (DEMO / "narration.md").write_text(
            f"# Narration\n\nThis voice is AI-generated (OpenAI `{tts['model']}`, voice `{tts['voice']}`). It is not a "
            f"recording of the author. Generated by `demo/scripts/build.py` from [narration.json](narration.json), "
            f"which also lists the source of each figure.\n\n{script}\n")
    print(f"{target} · {total / FPS:.1f} s · {len(shots)} shots · {len(subtitles)} subtitles")


if __name__ == "__main__":
    main()
