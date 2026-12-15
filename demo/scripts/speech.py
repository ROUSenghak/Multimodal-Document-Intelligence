"""The narration: hosted text to speech, then a transcription that checks every word and times it.

One request speaks the whole script, so the voice and rhythm stay consistent. The speech model tends to drop the end
of a text, so a closing line is added and cut off again, and a take whose transcription does not match the script is
thrown away and spoken again.
Takes are cached by script, voice and instructions, so a rebuild costs nothing.
"""
from __future__ import annotations

import difflib
import hashlib
import json
import re
import wave
from pathlib import Path

RATE = 24_000  # the speech endpoint's pcm: 24 kHz, 16-bit, mono
TAKES = 5
TAIL = "Thanks a lot for watching, and see you soon."  # spoken after the script, never used


def tokens(text: str) -> list[str]:
    """Comparable words: 'fourth-quarter' and '58.89' are two each, as the transcription may split them."""
    text = text.lower().replace("’", "'").replace("visualdoc", "visual doc")
    words = [w.strip("'") for w in re.findall(r"\d+|[a-z']+", text)]
    spoken = {"sixty": "60", "twelve": "12", "three": "3", "two": "2", "one": "1", "fourth": "4th"}
    return [spoken.get(w, w) for w in words if w not in {"th", "percent"}]


def narrate(story: dict, cache: Path) -> tuple[bytes, list[dict]]:
    """(pcm, words): the spoken script and each script word with its start and end in seconds."""
    tts, script = story["tts"], "\n\n".join(p["text"] for p in story["passages"])
    key = hashlib.sha256(json.dumps([tts, script]).encode()).hexdigest()[:16]
    audio, timing = cache / f"{key}.wav", cache / f"{key}.json"
    if not (audio.is_file() and timing.is_file()):
        cache.mkdir(parents=True, exist_ok=True)
        from openai import OpenAI
        client = OpenAI()
        for take in range(1, TAKES + 1):
            pcm = client.audio.speech.create(model=tts["model"], voice=tts["voice"], input=f"{script}\n\n{TAIL}",
                                             instructions=tts["instructions"], speed=tts["speed"],
                                             response_format="pcm").read()
            with wave.open(str(audio), "wb") as w:
                w.setparams((1, 2, RATE, 0, "NONE", ""))
                w.writeframes(pcm)
            heard = client.audio.transcriptions.create(model="whisper-1", file=open(audio, "rb"), language="en",
                                                       response_format="verbose_json", timestamp_granularities=["word"])
            words, missing = align(script, [(w.word, w.start, w.end) for w in heard.words])
            print(f"take {take}: {len(pcm) / 2 / RATE:.1f} s, not heard as written: {missing or 'none'}")
            if len(missing) <= 1:
                break
        else:
            raise SystemExit(f"no take matched the script in {TAKES} attempts")
        timing.write_text(json.dumps(words))
    with wave.open(str(audio)) as w:
        return w.readframes(w.getnframes()), json.loads(timing.read_text())


def align(script: str, heard: list[tuple[str, float, float]]) -> tuple[list[dict], list[str]]:
    """Times for each written word, from the transcription; unmatched words are spread between their neighbours."""
    written = [(m.group(), token) for m in re.finditer(r"\S+", script) for token in tokens(m.group()) or [""]]
    spoken = [(token, start, end) for word, start, end in heard for token in tokens(word)]
    times: list[tuple[float, float] | None] = [None] * len(written)
    blocks = difflib.SequenceMatcher(None, [t for _, t in written], [t for t, _, _ in spoken], autojunk=False)
    for block in blocks.get_matching_blocks():
        for i in range(block.size):
            times[block.a + i] = spoken[block.b + i][1:]
    missing = [word for (word, token), time in zip(written, times) if time is None and token]
    out, k = [], 0
    for match in re.finditer(r"\S+", script):  # back to one entry per written word
        count = max(1, len(tokens(match.group())))
        known = [t for t in times[k:k + count] if t]
        out.append({"word": match.group(), "start": known[0][0] if known else None, "end": known[-1][1] if known else None})
        k += count
    for i, word in enumerate(out):
        if word["start"] is None:
            before = next((w["end"] for w in reversed(out[:i]) if w["end"] is not None), 0.0)
            after = next((w["start"] for w in out[i + 1:] if w["start"] is not None), before + 0.3)
            word["start"], word["end"] = before, max(before, after)
    return out, missing


if __name__ == "__main__":  # offline self-check of the alignment
    words, missing = align("We got 58.89 percent. So we built VisualDoc.",
                           [("We", 0, .1), ("got", .1, .3), ("58.89%", .4, 1.5), ("So", 2, 2.1), ("we", 2.1, 2.2),
                            ("built", 2.2, 2.5), ("Visual", 2.5, 2.8), ("Doc", 2.8, 3.0)])
    assert not missing and words[2]["start"] == .4 and words[-1]["end"] == 3.0
    words, missing = align("with both sources.", [("with", 0, .2)])
    assert missing == ["both", "sources."]
    print("ok")
