# Demonstrating the financial PDF application

From the repository root, start the selected v1.3.1 application in offline mode.

```bash
VISUALDOC_LIVE=0 scripts/run_demo.sh
```

Open `http://127.0.0.1:8501` on the server or forward port 8501 to your browser. The launcher prints the VS Code proxy URL when provided by Onyxia. Loopback was browser-tested. An authenticated remote proxy must forward the Streamlit WebSocket and file-upload request. Set `PORT` to change the port.

Use the existing Python 3.12 GPU environment. The launcher reads the exact backend from local Git object `7cd1d0fa772ac496436d09d8c3fadfc35c6c0f44`, preserving the separate candidate used in notebook 16. A shallow checkout must include this revision. The current Streamlit view runs on this backend and uses the project data and OCR resources in place. The GPU profile requires the local ColQwen2 checkpoint and `cuda-torch2.14` encoder condition for new visual indexes. [Environment setup](../ssp_cloud.md)

## A five-minute walkthrough

1. Choose **Upload a PDF** and upload [the five-page Harbor Works filing](../../resources/demo/harbor_demo.pdf). It is a fictional document supplied for demonstrations. Confirm its filename, five pages and one OCR page.
2. Select **Build visual index** once. Wait for **Visual page index ready**. BM25 is available immediately. If GPU memory is occupied, the page displays the indexing failure and keyword search continues. Release the other GPU process and retry. A cached index becomes available immediately on a later upload of the same bytes.
3. Use **Quick answer** (B1) for reading and **Deep analysis** (the agent) for calculations. With **Conversational replies** on (Settings, the default), a follow-up such as "and in 2024?" is rewritten into a standalone question before retrieval; switch it off to send each question as typed, as evaluated. Click a page button to open its image in the viewer. Use zoom to inspect the two year columns or the scanned chart.
4. Offline mode runs real document processing and retrieval. Each answer says **Offline mode: no answer generated**. Page buttons show what the reader would receive. The offline agent performs scripted reader steps and reports zero model calls. For an example with an actual previously recorded paid answer, use [the historical Mattel calculation and its source page](demo_replay.md).

| Question to enter | Workflow | What the presenter can verify on the page |
|---|---|---|
| Where is Harbor Works' principal distribution center? | Direct | Halifax, p. 1. |
| What was Harbor Works' operating income in FY 2025? | Direct | CAD 24 million, p. 2. The adjacent 2024 column says 17. |
| Which region has the longer bar in the distribution chart? | Direct | Atlantic, p. 3. The scanned bar labels are difficult for OCR. Compare lengths on the rendered page. |
| What was the percentage change in revenue from 2024 to 2025? | Agent | Revenue rose from 100 to 120 CAD million, p. 2. The registered percentage-change calculation gives 20%. |
| What percentage of FY 2025 revenue was spent on capital equipment? | Agent | CAD 12 million spent, p. 4, divided by CAD 120 million revenue, p. 2, gives 10%. Inspect both operands and how the formula expresses its unit. |
| What was Harbor Works' share price on December 31, 2025? | Direct | The filing omits this price. A live answer should communicate insufficient evidence. No live abstention was measured on this fixture. |

The expected values above were read from the demonstration PDF. They are presenter checks. Live model outputs on these questions remain untested. For independent public filings, the sample selector includes Starbucks, Tractor Supply and Mattel when installed locally. [Filing manifest](../../data/external/independent_filings/manifest.json)

## With an authorized live reader

Upload only documents permitted for the configured provider. The online reader receives the question and selected page content. The server requires `OPENAI_API_KEY` in its process environment. A session ceiling of USD 0.10 is sufficient for a short demonstration, subject to the pre-call upper bounds. The ceiling applies to all browsers using the server.

```bash
VISUALDOC_LIVE=1 VISUALDOC_SESSION_CEILING_USD=0.10 scripts/run_demo.sh
```

Direct performs one reader request on a cache miss. The agent can search, read, zoom, extract page text and submit operands to a local deterministic calculator. In live mode inspect **Sources**, the quote match status and **How this answer was found**. A page may be cited correctly while the selected figure, year or interpretation is wrong. The calculator can refuse an incomplete quote or an incompatible operation. A matching quote locates evidence and does not establish financial correctness.

Use **Show technical details** (Settings) to inspect rankings, page text, model identity, budgets, cache status and tool calls. The comparison button can incur a second workflow's charges. A failed or timed-out request retains its charged upper bound. Stop prevents subsequent requests. A previously sent request may finish. The live reply cache is separate from the offline placeholder cache.

## CLI and local records

```bash
scripts/run_demo.sh ask resources/demo/harbor_demo.pdf \
  "What was Harbor Works' operating income in FY 2025?" --json
```

The same launcher selects the CLI backend. The example uses BM25 when the default CLI data directory has no compatible index. To use the demo's cached CUDA index and allow query encoding, place `--data-dir data/cache/demo` before `ask`, then add `--device cuda --encoder-condition cuda-torch2.14 --load-encoder` after the question. Add `--agent` for the optional tool loop. Live CLI requests require the explicit `--live` flag.

The UI stores uploads, page text, visual indexes, reply caches and run logs under `data/cache/demo/`. `VISUALDOC_DEMO_DATA_DIR` can select an isolated folder. A PDF content hash separates documents, a text-policy hash qualifies the OCR cache, and the visual index records model, revision, render profile and encoder condition. Chat histories are keyed by document hash. Treat local cache directories as document data. They include question, answer and evidence content. [Architecture](../architecture.md)

## Validation on the Onyxia instance

A headless Chromium session used the production launcher, uploaded the fixture and ran all six questions plus a repeated textual question. Both keyword and real CUDA visual retrieval were exercised. Every turn displayed the offline placeholder. All five answerable scenarios included the expected evidence in the displayed four pages under both retrievers. The visual chart question ranked p. 3 first. The multi-page question returned pp. 4 and 2 first. The repeat returned the same pages. This small, constructed document serves as an integration check.

Upload took 0.41 s. Indexing initially failed with a visible CUDA out-of-memory error during overlapping GPU workloads. BM25 still served all questions. After the other workload exited, index construction and the browser status update took 10.69 s for five pages on the A100 MIG slice. The first visual turn took 2.38 s from submit to card. Subsequent visual turns took 0.82–0.89 s. These measurements include the browser polling interval and exclude a paid reader. The scanned chart's OCR garbled both region labels, which illustrates the value of the page image.

Two scripted reader episodes separately exercised the actual v1.3.1 calculator, the uploaded document, its extracted text and citation checks. The registered change calculation returned 20 percent with p. 2. The two-page expression returned the numerical value 10 with pp. 2 and 4. The expression's unit field said “ratio” after multiplication by 100. Check the formula when interpreting free-expression units. No model selected these operands. The Streamlit AppTest suite passed 32 cases in 40.79 s against the selected backend, including invalid upload, cross-document isolation, cached replies, an insufficient-evidence reply, API failure, timeout and a calculation. Model replies there are mocked or placeholders.

The browser screenshot, per-question timing and displayed pages from this run are locally retained under `experiments/runs/demo_validation/`. The PDF, launch command and exact questions above can be used to repeat the checks. [Project validation status](FINALIZATION.md)
