# Demo video · recording and build

The video is built from a real recording of the application, slides drawn from the project's frozen results, and a narration with synchronized subtitles. Two cuts exist:

| Cut | App segment | Status |
|---|---|---|
| `offline` | Documents, the pages keyword search would read, the viewer, a scanned upload. Labelled **Offline mode · page search only · no answers generated** on screen and in the narration. | Built. No answer appears in it. |
| `live` | The five questions of the [demo guide](demo.md): an answer with its highlighted citation, a follow-up, a table, a Deep analysis calculation, an abstention. Labelled **Recorded live run**. | Built 2026-12-15 from a live run (keyword search; rehearsal and recording USD 0.058 charged upper bound). Quick answers replay the rehearsal's API replies, labelled *cached reply, no charge*; Deep analysis was called fresh. |

Never record the live cut against a mock server or from offline placeholders. `record.cjs live` refuses an app whose sidebar does not say **Live**, and footage in which an offline placeholder appears; it cannot detect a mock server, so check the served model under **Show technical details** before recording.

## Tools

- Playwright for Node, outside the repository: `npm i --prefix ~/.cache/visualdoc-pw playwright`. Its Chromium build must be installed (`npx --prefix ~/.cache/visualdoc-pw playwright install chromium`).
- An ffmpeg with libx264 and libass. The portable build in `imageio-ffmpeg` works (`pip install imageio-ffmpeg` in any environment, then point `FFMPEG` at `python -c "import imageio_ffmpeg; print(imageio_ffmpeg.get_ffmpeg_exe())"`), as does Homebrew's.
- A voice, set by `tts` in [narration.json](../tools/demo_video/narration.json). The default is OpenAI's `gpt-4o-mini-tts` (voice `marin`, with style instructions for a relaxed, conversational read). It needs `OPENAI_API_KEY` in the environment and costs about USD 0.02 for both cuts. Each segment's audio is cached in `experiments/runs/demo_video/tts_cache/`, so rebuilding is free until the text, voice or instructions change. The last slide credits the AI voice. For a free, robotic draft, set `"tts": {"provider": "say", "voice": "Samantha", "rate": 172}`. To compare voices, change `voice` (for example `cedar`, `coral` or `ash`) and rebuild.

## Offline cut

```bash
env -u OPENAI_API_KEY VISUALDOC_LIVE=0 VISUALDOC_DEVICE=off scripts/run_demo.sh      # terminal 1
NODE_PATH=~/.cache/visualdoc-pw/node_modules node tools/demo_video/record.cjs offline # terminal 2
OPENAI_API_KEY=... FFMPEG=/path/to/ffmpeg PYTHONPATH=src .venv/bin/python tools/demo_video/build.py offline
```

## Live cut

1. Rehearse first ([demo guide §1](demo.md#1-rehearse-with-real-answers-before-recording)) and check every printed answer against the PDF and the table in §2. Replace a question that fails; never edit an answer.
2. Start the app in live mode with conversational replies on, then record and build:

```bash
export OPENAI_API_KEY="$(security find-generic-password -a "$USER" -s visualdoc-openai -w)"
VISUALDOC_LIVE=1 VISUALDOC_CHAT=1 VISUALDOC_DEVICE=off VISUALDOC_SESSION_CEILING_USD=0.25 scripts/run_demo.sh
NODE_PATH=~/.cache/visualdoc-pw/node_modules node tools/demo_video/record.cjs live
FFMPEG=/path/to/ffmpeg PYTHONPATH=src .venv/bin/python tools/demo_video/build.py live
```

3. Watch `experiments/runs/demo_video/visualdoc_demo_live.mp4` in full. If an answer on screen differs from what the narration says (for example, the agent read other pages than in rehearsal), re-record or edit that segment's sentence in `narration.json` to describe what is on screen.

## Outputs

In `experiments/runs/demo_video/` (git-ignored): `visualdoc_demo_<cut>.mp4` (1920×1080, H.264, AAC, burned-in subtitles plus a soft English subtitle track), `visualdoc_demo_<cut>.srt`, `narration_<cut>.md` (the script with start times), the raw recording `app_<cut>.webm` with its `beats_<cut>.json`, and `work_<cut>/` (slides, per-segment audio and clips).

`build.py` gives each narration segment its own length. A slide is held for that length. An app segment plays the footage from its beat to the next one in about 60% of the narration (at most 3× faster; when longer, its start is cut so the result at its end stays), then holds the last frame so the answer stays on screen. The `live` narration names what the recorded answers show (for example 58.89%): if a new recording differs, edit that sentence. The subtitles follow each segment's sentences in proportion to their length.

## Sources of the figures

Every number on the slides and in the narration is from the frozen records, listed in `narration.json` under `sources`: the held-out contrast (research report §9.2–9.3), the extract-then-answer regression (E7), the five-filing run (§13) and accuracy by number of evidence pages (§9.3). The reply checker described in the video is chat-v1.1 ([conversation.py](../src/visualdoc/conversation.py)): rule-based, tested with unit, mocked-API and browser tests, not benchmarked. It does not check the segment, the basis (as reported or constant currency), quarter versus year, or a direction the verified answer does not state.
