"""Build the demo video from a recording, the narration and slides drawn here (docs/demo_video.md).

    FFMPEG=/path/to/ffmpeg .venv/bin/python tools/demo_video/build.py offline|live [RUN_DIR]

Needs a voice (narration.json "tts": OpenAI's speech endpoint with OPENAI_API_KEY, or macOS `say`), an ffmpeg with libx264 and libass (FFMPEG, else imageio-ffmpeg, else PATH), and
Pillow and PyMuPDF from the project environment. Reads RUN_DIR/app_<mode>.webm and beats_<mode>.json written by
record.cjs. Writes RUN_DIR/visualdoc_demo_<mode>.mp4, .srt and narration_<mode>.md.

Each narration segment sets its own length: a slide is held for it, and an app segment plays the footage between
its beat and the next one in about 60% of the narration (at most 3x faster, its start cut when longer), then
holds its last frame, so each answer stays on screen. Every figure on the slides is from the frozen records cited in narration.json.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import wave
from array import array
from pathlib import Path

import fitz
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
W, H, FPS = 1920, 1080, 30
GAP_S = {"within": 0.35, "between": 0.6}  # silence after a segment: inside the app walkthrough, or at a section change
FADE_S = 0.015  # ramp at each segment's edges, so joins do not click
VOICE_CREDIT = ""  # set by main(): who speaks, shown on the last slide
TTS_USAGE = {"calls": 0, "characters": 0}
INK, MUTED, LINE, ACCENT, BASE, TINT = "#0F172A", "#475569", "#DCE3EE", "#1D4ED8", "#B45309", "#F1F5FB"
FONT = "/System/Library/Fonts/HelveticaNeue.ttc"
FACE = {"regular": 0, "bold": 1, "medium": 10, "light": 7}
MATTEL = REPO / "data/external/independent_filings/pdfs/mattel_2024_q4_release.pdf"
HARBOR = REPO / "resources/demo/harbor_demo.pdf"


def ffmpeg() -> str:
    if os.environ.get("FFMPEG"):
        return os.environ["FFMPEG"]
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except ImportError:
        found = shutil.which("ffmpeg")
        if not found:
            sys.exit("No ffmpeg: set FFMPEG, pip install imageio-ffmpeg, or install ffmpeg")
        return found


def run(*args: str) -> None:
    subprocess.run([ffmpeg(), "-v", "error", "-y", *args], check=True)


def font(size: int, face: str = "regular") -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(FONT, size, index=FACE[face])


# --- slides ---------------------------------------------------------------------------------------------------


def canvas(kicker: str, title: str) -> tuple[Image.Image, ImageDraw.ImageDraw]:
    image = Image.new("RGB", (W, H), "white")
    draw = ImageDraw.Draw(image)
    draw.text((140, 110), kicker.upper(), font=font(26, "medium"), fill=ACCENT)
    draw.text((140, 150), title, font=font(60, "bold"), fill=INK)
    return image, draw


def page_image(pdf: Path, page: int, width: int, clip: tuple[float, float, float, float] | None = None) -> Image.Image:
    """A real page of a demo PDF, rendered; ``clip`` is a fraction of the page (x0, y0, x1, y1)."""
    p = fitz.open(pdf)[page - 1]
    rect = p.rect if clip is None else fitz.Rect(p.rect.width * clip[0], p.rect.height * clip[1],
                                                 p.rect.width * clip[2], p.rect.height * clip[3])
    pix = p.get_pixmap(clip=rect, matrix=fitz.Matrix(3, 3))
    image = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
    return image.resize((width, round(image.height * width / image.width)), Image.LANCZOS)


def framed(base: Image.Image, image: Image.Image, xy: tuple[int, int]) -> None:
    draw = ImageDraw.Draw(base)
    x, y = xy
    draw.rounded_rectangle((x - 2, y - 2, x + image.width + 1, y + image.height + 1), 10, outline=LINE, width=2)
    base.paste(image, xy)


def wrap(draw: ImageDraw.ImageDraw, text: str, f: ImageFont.FreeTypeFont, width: int) -> list[str]:
    lines, line = [], ""
    for word in text.split():
        trial = f"{line} {word}".strip()
        if draw.textlength(trial, font=f) <= width:
            line = trial
        else:
            lines.append(line)
            line = word
    return lines + [line]


def slide_title() -> Image.Image:
    image = Image.new("RGB", (W, H), "white")
    draw = ImageDraw.Draw(image)
    draw.rounded_rectangle((140, 380, 164, 404), 5, fill=ACCENT)
    draw.text((184, 366), "VisualDoc", font=font(44, "bold"), fill=INK)
    draw.text((140, 450), "Questions about financial reports,", font=font(64, "bold"), fill=INK)
    draw.text((140, 535), "answered with the page as evidence", font=font(64, "bold"), fill=ACCENT)
    draw.text((140, 660), "A technical walkthrough: page images, retrieval, a bounded agent", font=font(32), fill=MUTED)
    framed(image, page_image(MATTEL, 1, 420, (0.05, 0.02, 0.95, 0.62)), (1360, 300))
    return image


def slide_problem() -> Image.Image:
    image, draw = canvas("The problem", "The figures that matter are in the layout")
    table = page_image(MATTEL, 5, 900, (0.05, 0.17, 0.95, 0.415))
    chart = page_image(HARBOR, 3, 560, (0.02, 0.1, 0.98, 0.74))
    framed(image, table, (140, 320))
    framed(image, chart, (1180, 320))
    draw.text((140, 320 + table.height + 24), "A guidance table (Mattel, p. 5)", font=font(28, "medium"), fill=MUTED)
    draw.text((1180, 320 + chart.height + 24), "A scanned chart (demo filing, p. 3)", font=font(28, "medium"),
              fill=MUTED)
    y = 330 + table.height + 110
    for line in ["Extracted text can lose which number belongs to which column.",
                 "An analyst has to check the answer against the page, not trust it."]:
        draw.text((140, y), "·  " + line, font=font(34), fill=INK)
        y += 56
    return image


def box(draw: ImageDraw.ImageDraw, xy: tuple[int, int, int, int], title: str, body: list[str], *,
        strong: bool = False) -> None:
    draw.rounded_rectangle(xy, 18, fill=TINT if strong else "white", outline=ACCENT if strong else LINE, width=3)
    x0, y0, x1, _ = xy
    draw.text((x0 + 26, y0 + 24), title, font=font(30, "bold"), fill=INK)
    y = y0 + 76
    for line in body:
        for part in wrap(draw, line, font(24), x1 - x0 - 52):
            draw.text((x0 + 26, y), part, font=font(24), fill=MUTED)
            y += 34
        y += 8


def arrow(draw: ImageDraw.ImageDraw, x0: int, x1: int, y: int) -> None:
    draw.line((x0, y, x1 - 14, y), fill=MUTED, width=4)
    draw.polygon([(x1, y), (x1 - 18, y - 11), (x1 - 18, y + 11)], fill=MUTED)


def slide_architecture() -> Image.Image:
    image, draw = canvas("How it works", "Read the page images, then check the answer")
    top, bottom, width, gap = 320, 740, 300, 52
    steps = [("PDF", ["Uploaded or a sample filing", "Scanned pages get OCR text"], False),
             ("Find pages", ["Visual retrieval (ColQwen2) on a GPU", "Keyword search (BM25) on a laptop"], False),
             ("Read", ["Quick answer: a vision-language model reads the top 4 page images once",
                       "Deep analysis: an agent searches, reads, zooms; a calculator does arithmetic"], True),
             ("Check", ["Each citation is checked against the pages read", "Each quote is looked for on its page",
                        "Rule checks withhold a reply that changes a verified figure, year or sign"], True),
             ("Answer", ["Cited pages open with the quote highlighted", "Or: not in the document"], False)]
    for i, (title, body, strong) in enumerate(steps):
        x = 140 + i * (width + gap)
        box(draw, (x, top, x + width, bottom), title, body, strong=strong)
        if i:
            arrow(draw, x - gap + 6, x - 6, (top + bottom) // 2)
    draw.text((140, 800), "Follow-up questions are rewritten into a standalone question before search; earlier replies "
              "are never evidence.", font=font(28), fill=MUTED)
    return image


def bars(draw: ImageDraw.ImageDraw, origin: tuple[int, int], rows: list[tuple[str, float, str, str]], *,
         scale: float, label_width: int = 330, bar_h: int = 64, gap: int = 34) -> None:
    """Horizontal bars, one hue per entity, labelled directly; text in ink, never the series colour."""
    x, y = origin
    for name, value, shown, colour in rows:
        draw.text((x, y + bar_h / 2), name, font=font(30, "medium"), fill=INK, anchor="lm")
        length = max(8, round(value * scale))
        draw.rounded_rectangle((x + label_width, y, x + label_width + length, y + bar_h), 6, fill=colour)
        draw.text((x + label_width + length + 18, y + bar_h / 2), shown, font=font(32, "bold"), fill=INK,
                  anchor="lm")
        y += bar_h + gap


def note(draw: ImageDraw.ImageDraw, y: int, text: str) -> None:
    draw.text((140, y), text, font=font(26), fill=MUTED)


def slide_results() -> Image.Image:
    image, draw = canvas("What we measured", "Visual retrieval: +11.9 points on held-out questions")
    draw.text((140, 300), "Answer accuracy, 674 answerable held-out questions (MMLongBench-Doc), same reader",
              font=font(30), fill=MUTED)
    bars(draw, (140, 380), [("Keyword search (T1)", 208 / 674, "30.9%  (208)", BASE),
                            ("Visual retrieval (B1)", 288 / 674, "42.7%  (288)", ACCENT)], scale=1900)
    draw.line((470, 370, 470, 590), fill=LINE, width=2)
    y = 650
    for line in ["Difference +11.9 points, 95% CI [+8.8, +15.0]; 103 answers fixed, 23 broken. Smallest on "
                 "financial reports (+2.6).",
                 "Negative result kept: extracting each page before answering lost 6.9 points in development, "
                 "so we dropped it."]:
        for part in wrap(draw, line, font(32), 1640):
            draw.text((140, y), part, font=font(32), fill=INK)
            y += 48
        y += 22
    note(draw, 880, "Frozen protocol, test pool used once (2026-11-26). Source: docs/research_report.md §9.")
    return image


def slide_filings() -> Image.Image:
    image, draw = canvas("Financial filings", "The agent answers more, at about 3x the latency")
    draw.text((140, 300), "Correct answers, 60 questions on five filings unseen in development (application v1.1.0)", font=font(30), fill=MUTED)
    bars(draw, (140, 370), [("Quick answer (B1)", 29, "29 / 60", BASE), ("Deep analysis (agent)", 42, "42 / 60", ACCENT)],
         scale=24, label_width=360)
    draw.text((140, 640), "Median latency per question", font=font(30), fill=MUTED)
    bars(draw, (140, 710), [("Quick answer (B1)", 1.79, "1.79 s", BASE), ("Deep analysis (agent)", 5.13, "5.13 s", ACCENT)],
         scale=190, label_width=360)
    note(draw, 905, "13 answers fixed, 0 broken. Questions drafted by an AI model inside the project: small and not "
         "independent. The demo runs v1.3.1. Source: docs/research_report.md §13.")
    return image


def slide_next() -> Image.Image:
    image, draw = canvas("What we would improve", "Evidence across pages is the main limit")
    draw.text((140, 300), "Held-out accuracy (B1) by number of evidence pages the answer needs", font=font(30),
              fill=MUTED)
    bars(draw, (140, 370), [("1 page", 0.54, "54%", ACCENT), ("2–3 pages", 0.31, "31%", ACCENT),
                            ("4 or more", 0.13, "13%", ACCENT)], scale=1500, label_width=240)
    y = 720
    for line in ["Next: a human-written test set from outside the project.",
                 "Next: multi-page retrieval, so every page an answer needs is read.",
                 "Next: evaluate the conversational layer; today it is tested, not benchmarked."]:
        draw.text((140, y), "·  " + line, font=font(34), fill=INK)
        y += 60
    note(draw, 905, VOICE_CREDIT)
    return image


SLIDES = {"title": slide_title, "problem": slide_problem, "architecture": slide_architecture,
          "results": slide_results, "filings": slide_filings, "next": slide_next}

# --- audio, video, subtitles ------------------------------------------------------------------------------------


def speak(text: str, path: Path, tts: dict, cache: Path) -> float:
    """Narrate ``text`` into ``path`` (16-bit mono WAV) and return its length in seconds.

    provider "openai": one call to the speech endpoint, cached by (model, voice, instructions, text) so a rebuild
    costs nothing; the key comes from OPENAI_API_KEY. provider "say": macOS, free, robotic.
    """
    if tts["provider"] == "say":
        subprocess.run(["say", "-v", tts["voice"], "-r", str(tts["rate"]), "--data-format=LEI16@44100", "-o",
                        str(path), text], check=True)
    else:
        key = hashlib.sha256(json.dumps([tts["model"], tts["voice"], tts["instructions"], text]).encode()).hexdigest()
        cached = cache / f"{key}.wav"
        if not cached.is_file():
            from openai import OpenAI
            # pcm, not wav: the streamed WAV header carries a placeholder length.
            pcm = OpenAI().audio.speech.create(model=tts["model"], voice=tts["voice"], input=text,
                                               instructions=tts["instructions"], response_format="pcm").read()
            TTS_USAGE["calls"] += 1
            TTS_USAGE["characters"] += len(text)
            cache.mkdir(parents=True, exist_ok=True)
            with wave.open(str(cached), "wb") as w:
                w.setnchannels(1)
                w.setsampwidth(2)
                w.setframerate(24_000)  # the endpoint's pcm: 24 kHz, 16-bit, mono
                w.writeframes(pcm)
        shutil.copyfile(cached, path)
    with wave.open(str(path)) as w:
        params, samples = w.getparams(), array("h", w.readframes(w.getnframes()))
    ramp = min(len(samples) // 2, round(FADE_S * params.framerate))
    for i in range(ramp):
        samples[i] = int(samples[i] * i / ramp)
        samples[-1 - i] = int(samples[-1 - i] * i / ramp)
    with wave.open(str(path), "wb") as w:
        w.setparams(params)
        w.writeframes(samples.tobytes())
    return len(samples) / params.framerate


def frames(seconds: float) -> float:
    return round(seconds * FPS) / FPS


def label_filter(mode: str) -> str:
    text = ("Recorded live run · answers from the model API" if mode == "live"
            else "Offline mode · page search only · no answers generated")
    return (f"drawtext=fontfile=/System/Library/Fonts/SFNS.ttf:text='{text}':fontsize=26:fontcolor=white:"
            f"box=1:boxcolor=0x1D4ED8:boxborderw=10:x=w-tw-170:y=14")


def app_clip(source: Path, start: float, available: float, length: float, mode: str, out: Path) -> None:
    # The footage fills ~60% of the narration, at most 3x faster; when longer, its start (typing, waiting) is
    # cut so the result at its end stays, and the last frame (the answer) is held for the rest of the segment.
    speed = min(3.0, max(1.0, available / (0.6 * length)))
    shown = min(available, 0.6 * length * speed)
    start += available - shown
    run("-ss", f"{start:.3f}", "-t", f"{shown:.3f}", "-i", str(source), "-an", "-vf",
        # The 1600x900 recording at its native size (sharp), framed, with a top band for the mode label and a
        # bottom band for the subtitles, which would otherwise cover the chat input.
        f"setpts=PTS/{speed:.4f},fps={FPS},pad={W}:{H}:160:60:white,drawbox=x=158:y=58:w=1604:h=904:color=0xDCE3EE:t=2,"
        f"tpad=stop_mode=clone:stop_duration={length:.3f},"
        f"{label_filter(mode)},fade=t=in:st=0:d=0.25",
        "-t", f"{length:.3f}", "-c:v", "libx264", "-preset", "medium", "-crf", "16", "-pix_fmt", "yuv420p", str(out))


def slide_clip(image: Path, length: float, out: Path) -> None:
    run("-loop", "1", "-framerate", str(FPS), "-t", f"{length:.3f}", "-i", str(image), "-vf",
        f"fade=t=in:st=0:d=0.3,fade=t=out:st={length - 0.3:.3f}:d=0.3", "-c:v", "libx264", "-preset", "medium",
        "-crf", "16", "-pix_fmt", "yuv420p", "-r", str(FPS), str(out))


def chunks(text: str, limit: int = 66) -> list[str]:
    """Subtitle cues: sentences; a long one is halved at the space nearest its middle, preferring a comma."""
    out = []
    for sentence in re.split(r"(?<=[.!?:])\s+", text):
        parts = [sentence]
        while max(map(len, parts)) > limit:
            part = max(parts, key=len)
            cut = min((m.end() for m in re.finditer(r" ", part)),
                      key=lambda c: abs(c - len(part) / 2) - (8 if part[c - 2] == "," else 0))
            parts[parts.index(part):parts.index(part) + 1] = [part[:cut].strip(), part[cut:].strip()]
        out += parts
    return [c for c in out if c]


def stamp(seconds: float) -> str:
    ms = round(seconds * 1000)
    return f"{ms // 3_600_000:02d}:{ms // 60_000 % 60:02d}:{ms // 1000 % 60:02d},{ms % 1000:03d}"


def main() -> None:
    mode = sys.argv[1] if len(sys.argv) > 1 else "offline"
    run_dir = Path(sys.argv[2] if len(sys.argv) > 2 else REPO / "experiments/runs/demo_video")
    if mode not in {"offline", "live"}:
        sys.exit("mode must be offline or live")
    story = json.loads((HERE / "narration.json").read_text())
    segments = [s for s in story["segments"] if s.get("mode", mode) == mode]
    tts = story["tts"]
    global VOICE_CREDIT
    VOICE_CREDIT = (f"Narration: AI voice (OpenAI {tts['model']}, {tts['voice']})." if tts["provider"] == "openai"
                    else "Narration: synthetic voice (macOS say).")
    if mode == "live":
        VOICE_CREDIT += " App footage: a recorded live run of the application."
    work = run_dir / f"work_{mode}"
    work.mkdir(parents=True, exist_ok=True)
    beats = {b["id"]: b["t"] for b in json.loads((run_dir / f"beats_{mode}.json").read_text())["beats"]}
    order = list(beats)
    source = run_dir / f"app_{mode}.webm"
    if any("beat" in s for s in segments) and not source.is_file():
        sys.exit(f"No recording at {source}: run record.cjs {mode} first")

    clips, cues, script, t = [], [], [f"# VisualDoc demo narration ({mode})\n"], 0.0
    pcm = bytearray()
    for i, segment in enumerate(segments):
        wav = work / f"{i:02d}_{segment['id']}.wav"
        spoken = speak(segment["text"], wav, tts, run_dir / "tts_cache")
        following_beat = i + 1 < len(segments) and "beat" in segments[i + 1] and "beat" in segment
        length = frames(spoken + GAP_S["within" if following_beat else "between"])
        with wave.open(str(wav)) as w:
            params, data = w.getparams(), w.readframes(w.getnframes())
        pcm += data + bytes(round(length * params.framerate) * params.sampwidth - len(data))
        clip = work / f"{i:02d}_{segment['id']}.mp4"
        if "slide" in segment:
            png = work / f"slide_{segment['slide']}.png"
            SLIDES[segment["slide"]]().save(png)
            slide_clip(png, length, clip)
        else:
            start = beats[segment["beat"]]
            following = order[order.index(segment["beat"]) + 1]
            app_clip(source, start, beats[following] - start, length, mode, clip)
        clips.append(clip)
        parts = chunks(segment["text"])
        total = sum(len(p) for p in parts)
        cursor = t
        for part in parts:
            span = spoken * len(part) / total
            cues.append((cursor, cursor + span, part))
            cursor += span
        script.append(f"**{stamp(t)[3:8]}** · {segment['id']} · {segment['text']}\n")
        t += length

    narration = work / "narration.wav"
    with wave.open(str(narration), "wb") as w:
        w.setparams(params)
        w.writeframes(bytes(pcm))
    listing = work / "clips.txt"
    listing.write_text("".join(f"file '{c.name}'\n" for c in clips))
    joined = work / "joined.mp4"
    run("-f", "concat", "-safe", "0", "-i", str(listing), "-c", "copy", str(joined))
    srt = run_dir / f"visualdoc_demo_{mode}.srt"
    srt.write_text("\n".join(f"{n}\n{stamp(a)} --> {stamp(b)}\n{text}\n" for n, (a, b, text) in enumerate(cues, 1)))
    # ASS colours are &HAABBGGRR: an opaque ink (#0F172A) box, white text, in the bottom band.
    style = ("FontName=Helvetica Neue,FontSize=11,PrimaryColour=&H00FFFFFF,BackColour=&H002A170F,OutlineColour=&H002A170F,BorderStyle=3,"
             "Outline=5,Shadow=0,MarginV=14")
    out = run_dir / f"visualdoc_demo_{mode}.mp4"
    run("-i", str(joined), "-i", str(narration), "-i", str(srt), "-map", "0:v", "-map", "1:a", "-map", "2:s",
        "-vf", f"subtitles={srt}:force_style='{style}'", "-c:v", "libx264", "-preset", "slow", "-crf", "18",
        "-pix_fmt", "yuv420p", "-af", "aresample=48000,loudnorm=I=-16:TP=-1.5:LRA=11", "-ar", "48000",
        "-c:a", "aac", "-b:a", "192k", "-c:s", "mov_text", "-metadata:s:s:0", "language=eng",
        "-movflags", "+faststart", "-shortest", str(out))
    (run_dir / f"narration_{mode}.md").write_text("\n".join(script))
    print(f"{out} · {t:.1f} s · {len(segments)} segments · {len(cues)} subtitle cues · "
          f"{TTS_USAGE['calls']} new speech calls ({TTS_USAGE['characters']} characters)")


if __name__ == "__main__":
    main()
