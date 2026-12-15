# Demo video

[Watch or download the 96-second video](visualdoc_demo.mp4?raw=true) · [Subtitles](visualdoc_demo.srt) · [Transcript](narration.md)

VisualDoc answers five questions about Mattel’s fourth-quarter and full-year 2024 earnings release.

| File | Content |
|---|---|
| [visualdoc_demo.mp4](visualdoc_demo.mp4) | Original recording with edits, 1920×1080, 30 fps, H.264 and AAC, on-screen subtitles (13 MB). |
| [visualdoc_demo.srt](visualdoc_demo.srt) | The same subtitles as a file, for video platforms |
| [narration.md](narration.md) | The spoken script with its times |
| [narration.json](narration.json) | The script, the voice settings and the source of every figure |
| [scripts/](scripts/) | `record.cjs` records the application, `speech.py` makes the voice, `build.py` edits everything together |
| [docs/assets/images/](../docs/assets/images/) | [Thumbnail](../docs/assets/images/visualdoc_thumbnail.png), [interface](../docs/assets/images/visualdoc_interface.png), [table citation](../docs/assets/images/visualdoc_citations.png) and [calculation](../docs/assets/images/visualdoc_deep_analysis.png) |

## What is real, and what was edited

- Every answer, citation and highlight comes from the running application and the live OpenAI API. No answer is scripted or redrawn. The recorder types the questions, and draws the mouse pointer, which a browser recording does not include. Quick answers may be replayed from the application's own cache of earlier live replies; Deep analysis always runs fresh.
- **Waiting time is shortened.** The cuts happen while the application works. In this take Deep analysis needed about 15 seconds. The evaluated median times are on the results slide.
- The recording was made on a laptop, where pages are found by **keyword search**. The evaluation figures come from the GPU configuration with **visual search**. A note on the "How it works" slide says both.
- **The voice is AI-generated** (OpenAI text-to-speech). It is not a recording of the author.

## The five questions

Each answer was checked against the PDF.

| # | Question | Mode | What the filing says |
|---|---|---|---|
| 1 | What were Mattel's fourth-quarter 2024 net sales? | Quick | $1,646 million (p. 1) |
| 2 | How did that compare with the prior-year quarter? | Quick | Up 2% as reported, 3% in constant currency (pp. 1, 2) |
| 3 | What is Mattel's 2025 guidance for adjusted EPS? | Quick | $1.66 to $1.72 (p. 5, table) |
| 4 | What share of full-year 2024 net sales came from North America? | Deep | $3,168.1 million (p. 19) of $5,380 million (p. 5) = 58.89% |
| 5 | What was Mattel's share price at the end of 2024? | Quick | Not in the document |

To try them without a browser, use `rehearse`. It runs the same code and prints each answer, its sources and its cost, with a spend limit of USD 0.10:

```bash
PDF=data/external/independent_filings/pdfs/mattel_2024_q4_release.pdf
scripts/run_demo.sh rehearse "$PDF" --live \
  "What were Mattel's fourth-quarter 2024 net sales?" \
  "How did that compare with the prior-year quarter?" \
  "What is Mattel's 2025 guidance for adjusted EPS?" \
  "deep: What share of full-year 2024 net sales came from North America?" \
  "What was Mattel's share price at the end of 2024?"
```

These are selected demonstration questions. Deep analysis may cite different pages on another run. The recording is separate from the [evaluation](../docs/evaluation.md).

## Rebuild the video

Recording and speech generation make paid API calls. Work in a separate checkout because the build replaces the transcript, subtitles and screenshots.

You need the [local installation](../docs/local_mac.md) with the sample filings, an OpenAI key in the environment, Node, and two tools outside the repository:

```bash
npm i --prefix ~/.cache/visualdoc-pw playwright
npx --prefix ~/.cache/visualdoc-pw playwright install chromium
brew install ffmpeg          # or set FFMPEG to any build with libx264
```

The slides use macOS's Helvetica Neue. On another system, set `DEMO_FONT` to a font file.

**1. Record**, with the application live (a few US cents per take):

```bash
VISUALDOC_LIVE=1 VISUALDOC_CHAT=1 VISUALDOC_DEVICE=off VISUALDOC_SESSION_CEILING_USD=0.25 scripts/run_demo.sh   # terminal 1
NODE_PATH=~/.cache/visualdoc-pw/node_modules node demo/scripts/record.cjs                                        # terminal 2
```

The recorder refuses an application that is offline, and footage that contains an offline placeholder or an error. It cannot detect a mock server.

**2. Build** (about two minutes; add `--draft` for a fast preview):

```bash
.venv/bin/python demo/scripts/build.py
```

The video goes to `demo/output/visualdoc_demo.mp4`. The published copy in `demo/` stays unchanged.

**3. Watch it in full.** The narration names what is on screen (for example 58.89%). If a new recording differs, change the sentence in `narration.json`.

## Change the voice

Edit `tts` in `narration.json` (voice, speed or instructions) and rebuild. The whole script is spoken in one request, for a steady voice, and cached in `demo/output/speech/` until the script or the voice changes; a new take costs a few US cents. `speech.py` transcribes each take, rejects one with a missing word, and uses the word times to place the cuts and the subtitles.
