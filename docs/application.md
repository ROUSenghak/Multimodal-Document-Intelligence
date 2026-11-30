# The B1 application: usage and architecture

**What it does.** You give it a PDF and a question. It returns an answer, the pages it cites, and a short verbatim quote from each cited page. It also shows whether each quote was found on its page.

This is the validated baseline B1 (`docs/validated_baseline_b1.md`) packaged as a command-line tool and a small local web page. It is built from the same functions E8 measured, so it ships what was evaluated.

```
PDF ──► page images, 768 px short side (documents.render_pages)
     ──► ColQwen2 v1.0 MaxSim over every page (visual_index + retrieval.CachedVisualIndex)
     ──► top k = 4 pages
     ──► one gpt-6-luna call, contract b1: {answer, cited_pages, evidence[{page, quote}]}
     ──► citation check + grounding check (citations.py)
```

BM25 (native text, OCR below 30 words) is computed for every question and logged beside the visual ranking. It becomes the retriever only when the visual path cannot run, and the result records why.

---

## 1. Running it offline (no cost)

Use the project environment: `.venv/bin/python` (Python 3.12). If `import visualdoc` fails, prefix the commands with `PYTHONPATH=src`.

```bash
# Ask one question (BM25 fallback until the PDF has a visual index)
PYTHONPATH=src .venv/bin/python -m visualdoc.app ask data/documents/ch2.pdf "What does Cromwell's rule say about prior probability?"

# The same, as JSON
PYTHONPATH=src .venv/bin/python -m visualdoc.app ask data/documents/ch2.pdf "..." --json

# Build a visual index for a development document from notebook 04's E5 embeddings (no model needed)
PYTHONPATH=src .venv/bin/python -m visualdoc.app index data/external/mmlongbench_doc/documents/watch_d.pdf --from-e5-cache

# Start the web UI, then open http://127.0.0.1:8765
PYTHONPATH=src .venv/bin/python -m visualdoc.app serve
```

**Offline answers are placeholders.** `OfflineB1Reader` calls no model. It cites the first supplied page and quotes that page's first words, so the citation and grounding checks run on a reply of the right shape. The CLI, the JSON (`"offline_placeholder": true`) and the web page all mark the answer as **OFFLINE PLACEHOLDER**.

What runs as in B1 offline:
- retrieval and page selection;
- the request that would be sent, with its fingerprint, token bound and cost bound.

The citation and grounding checks also run, but on the placeholder reply, so their verdicts mean nothing. The web page greys them out and labels them *"computed on a placeholder reply"*. Offline run-log records report `charged_usd: 0` and no spend in the trace.

**Visual retrieval offline** needs two things:
- a page index for the PDF;
- a cached embedding for the exact question.

The E5 cache holds both, but only for the 20 development documents and their 175 benchmark questions. For any other question, the app falls back to BM25 and shows the reason: *"no cached ColQwen2 embedding for this question and the live encoder is off"*.

---

## 2. Live mode (paid; only with the owner's approval)

```bash
export OPENAI_API_KEY=...        # the app never reads .env
PYTHONPATH=src .venv/bin/python -m visualdoc.app ask data/documents/ch2.pdf "..." --live
PYTHONPATH=src .venv/bin/python -m visualdoc.app serve --live
```

- One B1 question (4 pages) has an upper bound of about **$0.0008** at list price: about 4,000 prompt tokens plus 800 output tokens.
- **Per-request ceiling:** `--max-request-usd`, default $0.01.
- **Session ceiling:** `--session-ceiling-usd`, default $0.10. It is cumulative for one process.
- Both ceilings are enforced by the pinned `check_profiled_request` before any call. The request's limit is the smaller of the per-request ceiling and the remaining session budget.
- The session is charged a request's upper bound when the request is sent. A call that fails or times out may still be billed, so it is still counted (E8's rule). If the reported token usage ever costs more than the bound, the difference is charged too.
- The client is `OpenAI(max_retries=0, timeout=120)`, the notebooks' settings. The library's default would silently retry twice, and each retry could be billed while the session is charged once.
- Before sending, the run log gets an `attempt` record (fingerprint, upper bound, charge). A call that raises gets an `attempt_failed` record. Every answered question gets an `answer` record with `mode` and `charged_usd`.
- `gpt-6-luna` is an alias. The served model and system fingerprint are recorded per call. The app warns when either changes within a session, because AGENTS.md treats that as a new condition. Replies served from the cache are checked the same way, because the cache key does not include the served model (§5).

---

## 3. Visual index and the live encoder

**Store.** The index is stored at `data/cache/app/visual_index/vidore--colqwen2-v1.0-hf@ddc07d2317c8/short768-long1536/<pdf sha256>.safetensors`:
- one file per document, one bf16 matrix (tokens × 128) per page;
- the key is (PDF SHA-256, render profile, model id, model revision). It is written inside the file and checked on every load, so a file stored under another key raises `IndexKeyMismatch` instead of being reused;
- writes are atomic: temporary file, fsync, rename.

**Query embeddings** are stored in `.../queries/<sha256 of the exact question>.safetensors`.

**Building an index with the encoder:**

```bash
PYTHONPATH=src .venv/bin/python -m visualdoc.app index <pdf> --load-encoder
```

`--load-encoder` runs notebook 04's two-pass encoding:
- pass 1 runs the vision tower alone;
- pass 2 runs the language model with a stub that returns the pass-1 features.

E5 showed that these two passes are bitwise identical to a single pass, and that they fit in 8 GB of memory. About 13 s per page on the M1. The GPU cache is emptied after each pass, as in notebook 04.

**The encoder must be E5's encoder.** Before encoding anything, it checks:
- the SHA-256 of `preprocessor_config.json` and `tokenizer.json`;
- the preprocessing settings: min/max pixels 3,136 / 602,112, patch 14, merge 2;
- torch 2.15.0 and transformers 5.23.0;
- the processor's prompts and query rule: `"Query: "` + question + 10 × `<|endoftext|>` + newline, observed on a probe text;
- the SHA-256 of the 4.4 GB weights. This is hashed once per file version (size and modification time) and recorded in `encoder_work/weights_check.json` and in each index's metadata.

The expected values are E5's (`E5_ENCODER_IDENTITY`); a test compares them with the E5 cache's `config.json`. Any difference raises an error, and the app falls back to BM25 with that reason.

Pass-1 features are kept under a folder named after the model, revision and settings, so features from other settings are never reused.

**Not executed in tests.** The checkpoint (`data/cache/hf/colqwen2-v1.0-hf@ddc07d2317c8/model.safetensors`, 4.4 GB) is an iCloud placeholder on this machine. The app checks it with `os.stat` only and refuses to enable the encoder without opening it.
- The tests run the encoder's orchestration on a small fake model.
- They run the identity checks on the real small files and the real processor, with a guard that fails if anything opens the weights.

---

## 4. Architecture

| Module | Role | State |
|---|---|---|
| `documents.py` | PDF validation, SHA-256, text (native + OCR), 768-px rendering | pinned (E8 hashes) |
| `retrieval.py` | BM25, `maxsim_score`, `CachedVisualIndex` | pinned |
| `answering.py` | `LUNA_PROFILE`, contract `b1`, request builder, token/cost guard, parser | pinned |
| `citations.py` | citation check, quote and numeric grounding | pinned |
| `pipeline.py` | `answer_question_b1` (retrieve, read, verify), `Budget`, `JsonlReplyCache`, `append_run_log` | pinned |
| `visual_index.py` | bf16 safetensors codec (NumPy only), keyed store, E5 importer, `ColQwen2Encoder` (lazy torch) | **new** |
| `app.py` | `B1App` service: documents, index, guards, caches, run log; CLI | **new** |
| `web.py` | stdlib `http.server` UI: one HTML page, no JavaScript | **new** |

**The pinned modules are not edited.** `tests/test_b1.py` checks their SHA-256 against the frozen E8 specification. Each question goes through `pipeline.answer_question_b1` unchanged.

**Files written** (all git-ignored, under `data/cache/app/`):
- `visual_index/`: the page and query embeddings;
- `replies_offline.jsonl` and `replies_live_gpt-6-luna.jsonl`: separate reply caches, so a placeholder can never be replayed as a live answer. Failed replies are not cached;
- `run_log.jsonl`: JSON lines in `append_run_log`'s format, plus `record`, `mode`, `charged_usd` and `time`. Live mode writes an `attempt` record before each send, then `answer` or `attempt_failed`. An `answer` record holds the full B1 result. Its trace is retrieve, read, verify, plus `baseline_retrieve` (the BM25 pages logged beside). `append_run_log` itself cannot carry the mode or the charge, so the app writes these lines directly;
- `uploads/<sha256>.pdf`: uploaded PDFs. A refused upload (corrupt, encrypted, too long, pool) is deleted;
- `encoder_work/`: temporary pass-1 features, deleted after pass 2, and the weights hash record.

**Web UI safeguards:**
- it binds to 127.0.0.1 only and accepts only a `127.0.0.1` or `localhost` Host header, on GET and POST;
- every POST needs a random per-server token, compared as bytes. The upload form carries it in its URL, so it is checked before the body is read;
- request bodies are bounded before they are read (uploads 50 MB, forms 64 KB);
- each connection has a 15 s socket timeout, so an idle client cannot block the single-threaded server;
- `k` must be a whole number;
- every user or model string is HTML-escaped;
- a Content-Security-Policy forbids scripts, and page images carry `Cross-Origin-Resource-Policy: same-origin`.

**Untouched test pool.** `resources/mmlongbench_doc_documents.json` lists all 135 MMLongBench-Doc document names at revision `2ff6aa92…`. It was built from the `doc_id` column only; document names are level-0 frame metadata in `experiments/test_pool_ledger.md`. A test pins the file's SHA-256.
- The app refuses any of the 115 names outside the 20 development documents, whether or not the file is on disk, for a path, an `ask` or an upload. The UI lists only the 20 plus `data/documents/`.
- It also refuses by SHA-256 the one pool PDF whose bytes were on disk. The 3 other pool PDFs on disk are iCloud placeholders and were not read.
- **The check is mainly by name.** A renamed copy of any other pool PDF is not recognised. The final-evaluation protocol remains the safeguard.

---

## 5. Known limitations

- **Text is extracted twice per question.** The app extracts page text once per document, for BM25 logging and display. `answer_question_b1` extracts it again internally. That is negligible for born-digital PDFs but costs OCR time on scanned pages. Removing it would mean changing a pinned module.
- **Cached replies can be refused near the session ceiling.** The pinned pipeline checks the cost ceiling before it looks up the reply cache. Once the remaining session budget is below one request's upper bound, even a cached reply is refused.
- **The reply cache is keyed by request fingerprint only, with one file per mode and model.** The B1 specification asks for a key of (fingerprint, served model). The served model is only known after the call, so it is recorded with each reply instead. A replayed reply's served model and fingerprint are checked against the requested model and against the session's first reply, and a mismatch is shown as a warning.
- **Grounding is a trust signal for the reader, not a correctness signal.** E8 found it anti-predictive of correctness. Nothing in the app uses it to retry or repair an answer.
- **No adaptive retrieval.** E9 tests it. `k` (1–10, default 4) is the only retrieval parameter.

## 6. Tests

```bash
PYTHONPATH=src .venv/bin/python -m pytest -q
```

| File | What it checks |
|---|---|
| `tests/test_visual_index.py` | Codec: rewrites E5 files byte for byte. Keys and atomic writes. Key-mismatch refusal. Fake-model two-pass encoding equals one pass. Encoder identity: constants equal E5's `config.json`; the real small files and processor pass; a different encoder is refused; weights hashed once; the weights file is never opened. All 175 frozen E5 visual rankings reproduced from the cached embeddings, with scores within 1e-5 (skipped as a whole, never shrunk, if a manifest is missing). Store import from two PDFs reproduces their frozen rankings. |
| `tests/test_app.py` | Offline answers. BM25 fallback with its recorded reason. Visual retrieval with a fake encoder. Ceilings refuse before any call. Cache hits across sessions. Pool guard by name, on disk or not, and by hash. Live client settings (a fake `openai` module). Attempt records. CLI. The app rebuilds 14 frozen E8 L-B1 requests byte for byte, and parses their frozen replies identically. |
| `tests/test_web.py` | The server on an ephemeral port: JSON API, HTML escaping, token and Host checks on GET and POST, strict `k`, size limits, an idle connection, uploads, thumbnails, offline labels, cost refusal, API failure. |

---

## 7. VisualDoc AI v1.0: agent mode, zoom, calculator

v1.0 keeps B1 as the default workflow and adds an **optional, experimental agent mode** (`docs/v1_implementation_contract.md`). It is a human-supervised assistant for English financial documents of up to 200 pages, digital, scanned or mixed. It shows its evidence; it does not make financial decisions.

```
PDF ──► B1's retrieval (ColQwen2, or BM25 with the reason) ──► top 4 pages (the warm start)
    ──► gpt-6-luna chooses one tool per call, at most 8 calls:
          search_pages · read_pages · extract_text · zoom_region · calculate · finish
    ──► finish is validated (pages seen? calculation exists, succeeded, equals the answer, operand pages cited?)
    ──► answer | "Not answerable", cited pages, quotes, calculation (formula, operands, checks), full trace
```

| Module | Role |
|---|---|
| `agent.py` | The bounded loop (E10's design): one tool per call, strict tool schemas, budgets for calls, pages, zooms, text, calculations, time and cost (checked before every call), forced finish, `finish` validation, trace |
| `tools.py` | `zoom_region`: a normalised box of the page image, re-rendered **from the PDF** at up to 4× (rotation-aware). `page_text_result`: the frozen text policy (native layer, OCR below 30 words), labelled when it comes from OCR |
| `calculator.py` | Exact `Decimal` arithmetic over operands quoted from the document, after provenance (page seen, quote on the page, value in the quote and on the page), unit, currency, scale and period checks (a free expression may mix periods only when every operand names its year, and is then flagged). Free expressions are parsed by a whitelist, never `eval`. 15 registry metrics state their definition and convention |

**How to read an agent answer.** The page shows:
- the answer and any warnings (an OCR page cited, a number not found on its page, a formula written by the model);
- the calculation, with its formula, operands, quotes and failed checks;
- the evidence quotes;
- every page and region looked at, with thumbnails;
- the step-by-step trace, with cost and time.

**A valid citation is not a correct answer, and correct arithmetic is not a correct financial interpretation.** Check the operands and the metric's definition.

**Usage**

```bash
# Offline (placeholder reader): exercises retrieval, tools, checks and the trace
PYTHONPATH=src .venv/bin/python -m visualdoc.app ask report.pdf "What was net income in 2025?" --agent

# Index an unseen PDF with ColQwen2 (CPU here; see §8 for the speed), then serve the web page
PYTHONPATH=src .venv/bin/python -m visualdoc.app index report.pdf --load-encoder --device cpu
PYTHONPATH=src .venv/bin/python -m visualdoc.app serve --load-encoder --device cpu
```

The web page has:
- a **workflow selector** (B1 or agent);
- a **document panel**: page count; digital, scanned or mixed; whether a visual index exists;
- a **Build visual index** button, which runs in a background thread with progress, while questions keep working with BM25.

The JSON API takes `"mode": "agent"` on `POST /api/ask`, and `POST`/`GET /api/index` start and poll index jobs.

**Live mode** uses the same per-request and session ceilings as B1.
- Each agent call's upper bound is charged before it is sent.
- An episode stops when the next call could break a ceiling.
- If an episode stops on an API error, B1 answers instead when the budget allows, and the page says so.

**Limits of the agent mode.**
- It is not validated as better than B1. E10's frozen verdict was `regression` on the broken-ratio rule, with +8 questions net, and on the two development 10-Ks it gained nothing. The v1.0 financial evaluation (notebook 11) measures it once.
- Scanned pages are read from their images. Their text, used by search fallback, quotes and the calculator's provenance check, comes from Tesseract OCR and can be wrong: the calculator then refuses an operand it cannot find, and says why.

## 8. Deployment procedure

**Declared deployment environment.**
- Linux x86-64: the ENSAE-ENSAI Datalab, `vscode-python-gpu`.
- Python 3.12, `.venv` built from `requirements/lock-2026-11-26.txt` (torch 2.15.0+cpu, transformers 5.23.0, PyMuPDF 2.1).
- No system Tesseract: PyMuPDF's built-in OCR with `resources/tessdata`.

1. **Environment.** Follow `docs/ssp_cloud.md` §2, which covers `.venv`, `pip install -r requirements.txt` and `pip check`. Then run `PYTHONPATH=src .venv/bin/python -m pytest -q`.
   - Expected: everything passes except `test_documents.py::test_page_text_equals_the_text_pinned_by_the_e3_spec[bdf54dxa.pdf-11-True]`, an x86 OCR difference (`docs/PROGRESS.md`, 2026-11-26).
2. **Encoder weights.** Download `vidore/colqwen2-v1.0-hf` at revision `ddc07d23` (4.4 GB) into `data/cache/hf/colqwen2-v1.0-hf@ddc07d2317c8/`. The encoder checks its SHA-256 (`2f6dbf32…`) and the processor files before its first use.
3. **Start.**

   ```bash
   PYTHONPATH=src .venv/bin/python -m visualdoc.app serve --load-encoder --device cpu
   ```

   Add `--live` with `OPENAI_API_KEY` exported for real answers; that is paid, so get the owner's approval. The server binds to `127.0.0.1:8765` and accepts only that Host.
   - **On the Datalab,** also run `export OPENAI_BASE_URL=https://api.openai.com/v1` first. The Datalab exports that variable as an empty string, and the OpenAI client then fails with "missing http:// protocol". The app's live client does not override it.
4. **Indexing speed.** Measured 2026-11-27 on the Datalab's 8-core quota (AMD EPYC 7702, no native bf16): about **115 s per page** on the CPU, so a 200-page filing takes about 6 h.
   - Until a PDF is indexed, both workflows use BM25 and say so.
   - The A100 MIG slice indexes about **0.7 s per page**, but only with torch 2.14.0+cu126 (`.venv-cu126`), because the driver (565) cannot run the pinned torch 2.15.0.
   - That route is `--device cuda --encoder-condition cuda-torch2.14`. It is a declared new encoder condition, recorded in every index it builds, and it needs the owner's approval.
   - Its parity gate against E5 failed: top-4 set equal for 81/118 development questions (gate: 90 %), with recall@4 0.736 vs 0.726 (`docs/PROGRESS.md`).
   - An index built under one condition is never used by an app running the other: the app falls back to BM25 and says why.
5. **Data and logs.** Everything the app writes is under `data/cache/app/` (git-ignored): uploads, indexes, zoom crops, reply cache, run log.
6. **Remote access** through the Onyxia or VS Code port proxy is **untested**. The page uses absolute paths, and the server refuses any Host other than `127.0.0.1`/`localhost` by design. Use it from a browser on the same machine, or through an SSH tunnel that preserves the `localhost` Host.

**Tests for v1.0.**
- `tests/test_calculator.py`: exact results, every refusal path, the no-`eval` guarantee, the registry.
- `tests/test_tools.py`: zoom from the PDF, rotation, scanned pages, text truncation.
- `tests/test_agent.py`: every tool, limit, invalid call and `finish` rule, with scripted models.
- `tests/test_app_v1.py`: agent mode offline and with a mocked API, spending, B1 fallback, index jobs, encoder conditions, web routes.

## 9. Streamlit demo (2026-11-30)

A demo front end over `B1App`: `src/visualdoc/streamlit_app.py`. It is a new module that calls only the application's public methods, so every measured module, guard and check is unchanged.

**Start** (GPU environment `.venv-cu126`; `pip install -r requirements/demo.txt` once):

```bash
scripts/run_demo.sh                    # offline: retrieval runs, answers are labelled placeholders
VISUALDOC_LIVE=1 scripts/run_demo.sh   # live: paid calls to gpt-6-luna, session ceiling $1.00
```

The script prints the address to open. On the Datalab, that is the VS Code proxy address `…/proxy/8501/`.

**What the page offers:**
- **Documents:** five sample filings (AMD, Boeing, Microsoft and Nike 10-Ks, PepsiCo's Q1 2023 earnings release), or a PDF upload (50 MB, 200 pages).
- **Visual index:** a build button with a progress bar. Questions use BM25 until the index exists.
- **Questions:** example-question buttons, and a choice of B1 or the agent.
- **Answers:** the cited pages, the citation check, time and cost, and tabs for:
  - the evidence quotes;
  - the pages read;
  - the agent's steps;
  - the calculator's operands, checks and refusals;
  - zoomed regions.

**Settings** (environment):

| Variable | Effect | Default |
|---|---|---|
| `VISUALDOC_LIVE=1` | paid answers | offline |
| `VISUALDOC_SESSION_CEILING_USD` | session ceiling on the charged upper bound | 1.00 |
| `VISUALDOC_DEMO_DATA_DIR` | data folder | `data/cache/demo`, git-ignored |
| `VISUALDOC_DEVICE` | encoder device | `cuda` when available |
| `VISUALDOC_ENCODER_CONDITION` | encoder condition | `cuda-torch2.14` on the GPU |

**Notes:**
- **Sample indexes.** The five filings' visual indexes are byte copies of the fin_eval indexes (condition `cuda-torch2.14`) in `data/cache/demo/visual_index/`. On the A100, a new upload indexes in about 0.7 s per page.
- **First question.** It loads the 4.4 GB encoder (about 30 s). Later questions encode in under a second.
- **Proxy settings.** XSRF and CORS checks are disabled in the launcher, because the Datalab's authenticated proxy rewrites the request origin. Do not expose the port any other way.
- **Not part of the evaluation.** The demo is a front end, not a measured system: fin_eval_v1 measured `B1App` directly.
- **Checked offline (2026-11-30)** with Streamlit's `AppTest`:
  - the page loads;
  - B1 and agent episodes run with ColQwen2 visual retrieval on the GPU;
  - the answer, metrics, tabs and page images render.

  Live answers and access through the Datalab proxy are not yet checked.
