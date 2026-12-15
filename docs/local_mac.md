# Running VisualDoc on a Mac (local mode)

The same application and launcher run in two modes. `scripts/run_demo.sh` uses `.venv-cu126` when that folder exists, which makes it GPU mode on Onyxia. Otherwise it uses `.venv`, which makes it local mode on a Mac. `VISUALDOC_VENV=<folder>` overrides the choice. The launcher sets `HF_HUB_OFFLINE=1`, so no model is ever downloaded at run time.

| | Local mode (Apple-silicon Mac) | GPU mode (Onyxia) |
|---|---|---|
| Environment | `.venv`, from `requirements/local.txt` (about 0.7 GB, no torch) | `.venv-cu126`, torch 2.14.0+cu126 ([setup](ssp_cloud.md)) |
| PDF processing and OCR | Local. PyMuPDF bundles Tesseract and `resources/tessdata/` supplies the English model, so no Homebrew package is needed | Same |
| Page retrieval | Keyword search (BM25). Visual retrieval only if you install the optional checkpoint (below) | ColQwen2 on CUDA |
| Answers | None offline (the page says so), or the OpenAI API with `VISUALDOC_LIVE=1` (paid) | Same |
| Research notebooks | Light ones only. Encoding and evaluation stay on Onyxia or follow [reproducibility](reproducibility.md) | All |

## Requirements

- An Apple-silicon Mac running macOS 14 or later. 8 GB of RAM is enough for local mode.
- Python 3.12 (`python3.12`, from python.org or `brew install python@3.12`) and git.
- About 1 GB of free disk space. Optional visual retrieval needs about 6 GB more.
- A folder **outside** iCloud Drive. On this Mac, Desktop and Documents sync to iCloud, and iCloud can turn large files into empty placeholders. `weights_problem()` in `visual_index.py` already guards against that for the model weights.

## 1. Clone

```bash
mkdir -p ~/Projects && cd ~/Projects
git clone --branch consolidation/v1.4 https://github.com/ROUSenghak/Multimodal-Document-Intelligence.git
cd Multimodal-Document-Intelligence
```

Use a full clone, not `--depth 1`: the launcher extracts the selected backend from commit `7cd1d0f`.

## 2. Install

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -c requirements/lock-2026-11-26.txt -e ".[llm,dev]" -r requirements/local.txt
.venv/bin/python -m pip check
```

The lock file only constrains versions. It installs nothing that the command does not request, and it keeps the shared packages (PyMuPDF 2.1, numpy, pandas, openai) at the versions the research used.

Check the installation offline. The suite takes about 3 minutes and some tests are skipped because torch, git-ignored caches or benchmark PDFs are absent:

```bash
env -u OPENAI_API_KEY VISUALDOC_LIVE=0 HF_HUB_OFFLINE=1 .venv/bin/python -m pytest -q
```

## 3. Configure (optional)

**Sample filings.** The three public filings in the sidebar are not committed. This fetches them, about 20 MB, and keeps each file only if its SHA-256 matches `manifest.json`:

```bash
mkdir -p data/external/independent_filings/pdfs
.venv/bin/python -c 'import json; [print(n, f["url"], f["sha256"]) for n, f in json.load(open("data/external/independent_filings/manifest.json"))["files"].items() if f["role"] == "demo"]' |
while read -r name url sha; do
  out=data/external/independent_filings/pdfs/$name.pdf
  curl -fsSL -A Mozilla/5.0 -o "$out.part" "$url" && echo "$sha  $out.part" | shasum -a 256 -c - && mv "$out.part" "$out"
done
```

Without them, upload any PDF, for example the fictional five-page filing `resources/demo/harbor_demo.pdf`.

**API key, for live answers only.** The application reads `OPENAI_API_KEY` from the environment. It never reads `.env`. Keep the key in the macOS Keychain rather than in a file or in your shell history:

```bash
security add-generic-password -a "$USER" -s visualdoc-openai -w   # prompts for the key once
export OPENAI_API_KEY="$(security find-generic-password -a "$USER" -s visualdoc-openai -w)"
```

| Variable | Default | Meaning |
|---|---|---|
| `VISUALDOC_LIVE` | `0` | `1` sends the selected pages to the reader model (paid) |
| `VISUALDOC_SESSION_CEILING_USD` | `1.00` | Spend ceiling for one server process |
| `VISUALDOC_CHAT` | `1` | `0` starts with conversational replies off: each question is sent as typed, with no extra call |
| `VISUALDOC_DEMO_DATA_DIR` | `data/cache/demo` | Uploads, page text, indexes and logs. Git-ignored, but they contain document content |
| `VISUALDOC_DEVICE` | automatic | `off` gives keyword search only. `mps` is the automatic choice on a Mac when the checkpoint is present |
| `PORT` | `8501` | Local port. The server listens on 127.0.0.1 only |

## 4. Launch

```bash
VISUALDOC_LIVE=0 scripts/run_demo.sh      # offline: documents, search and the viewer run; no answer is generated
VISUALDOC_LIVE=1 scripts/run_demo.sh      # live: paid calls, after exporting OPENAI_API_KEY
```

Open <http://127.0.0.1:8501>. The terminal prints `visual retrieval off, keyword search only: …` when the checkpoint or torch is absent. That message is expected in local mode. Stop the server with Ctrl-C.

Without `OPENAI_API_KEY`, `VISUALDOC_LIVE=1` still starts, in offline mode, and the page explains how to fix it. To rehearse a whole conversation, with the follow-up rewriting and checks the browser uses, run `scripts/run_demo.sh rehearse FILE.pdf "question" "follow-up" --live` ([demo guide](demo.md)).

The same backend works without a browser:

```bash
VISUALDOC_LIVE=0 scripts/run_demo.sh ask resources/demo/harbor_demo.pdf "What was Harbor Works' operating income in FY 2025?" --json
```

## Measured on a MacBook Air M1, 8 GB (2026-12-15, offline)

| Step | Result |
|---|---|
| Light environment | 0.7 GB on disk |
| Upload `harbor_demo.pdf` (5 pages, 1 OCR page) and ask in Chrome | Document ready in 1 s, answer card in 0.7 s |
| Streamlit server after that question | About 215 MB of memory |
| 109-page annual report: first open (4 OCR pages), BM25 and the answer step | 5.7 s, 160 MB peak per process |
| The same question again (page text cached) | 1.1 s |

## Optional: visual retrieval on the Mac

This mode is not needed for the demo and is not installed by the steps above. It needs about 6 GB of disk (torch about 0.4 GB, weights 4.4 GB, plus temporary features). Encoding runs on the Apple GPU (MPS) in two passes, so that the 2.2-billion-parameter model fits in 8 GB. It takes about 10–13 s per page, so roughly 20 minutes for a 100-page filing. Close other large applications while it runs.

```bash
.venv/bin/python -m pip install -c requirements/lock-2026-11-26.txt -e ".[visual]"
.venv/bin/hf download vidore/colqwen2-v1.0-hf --revision ddc07d2317c80f75fc742b7362ee9ad1912908f9 \
  --local-dir data/cache/hf/colqwen2-v1.0-hf@ddc07d2317c8
```

Restart the launcher. The sidebar then offers **Build visual index**. The checkpoint is verified against the pinned sizes and hashes before use. `VISUALDOC_DEVICE=off` turns visual retrieval off again without uninstalling anything.

## GPU mode (Onyxia)

GPU mode is unchanged: same branch, `.venv-cu126`, the checkpoint under `data/cache/hf/`, and the same launch command. [Onyxia setup](ssp_cloud.md). Commit on Onyxia and `git push` before you stop a service, so that work there reaches GitHub. Its disk is not durable.

## Troubleshooting

- `No Python environment at .venv`: run step 2 from the repository root.
- `Port 8501 is already in use`: `PORT=8502 scripts/run_demo.sh`.
- `CERTIFICATE_VERIFY_FAILED` from Python's own downloads (not pip): run `/Applications/Python 3.12/Install Certificates.command` once.
- Disk space: `rm -rf data/cache/demo` removes uploads, page text, indexes and logs. The application rebuilds them as needed.
