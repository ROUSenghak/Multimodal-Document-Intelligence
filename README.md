# VisualDoc

Ask a question about a financial PDF, then open the cited page to check the answer. VisualDoc reads page images so the model can see table columns, charts and scanned text. It highlights supporting quotes when it can locate them.

**[Watch the 96-second demo](demo/visualdoc_demo.mp4?raw=true)** · [Subtitles](demo/visualdoc_demo.srt) · [Run locally](#run-locally) · [Evaluation](docs/evaluation.md) · [Research notebooks](notebooks/README.md)

[![VisualDoc calculates North America’s share of Mattel’s sales and highlights the source row in the filing](docs/assets/images/visualdoc_interface.png)](demo/visualdoc_demo.mp4?raw=true)

The demo combines North American sales from page 19 with total sales from page 5. It uses keyword search, live model answers and synthetic narration. Waiting times are shortened. [Recording details and transcript](demo/README.md)

## How it works

The Python pipeline extracts page text with PyMuPDF and uses Tesseract OCR when needed. It ranks pages with ColQwen2 visual embeddings or BM25 keyword search. The Streamlit interface supports follow-up questions and opens citations in a PDF viewer.

- **Quick answer** sends up to four retrieved pages to an OpenAI vision-language model in one reading step.
- **Deep analysis** lets a bounded agent search again, inspect page regions and pass quoted figures to a decimal calculator.

The application checks citations, quotes and figures against the pages it read. A valid citation can still point to the wrong year. Check the highlighted evidence before using a number.

## What the experiments found

| Evaluation | Result | Limitation |
|---|---|---|
| MMLongBench-Doc, 674 answerable questions on 110 held-out documents | With the same reader, visual search improved accuracy from **30.9% to 42.7%**. It fixed 103 answers and broke 23. | The gain was only 2.6 percentage points on the 77 financial questions. Partial list matches count as correct. |
| Five previously unseen filings, 60 questions | Deep analysis answered **42/60** correctly versus **29/60** for Quick answer. Median latency rose from 1.79 to 5.13 seconds. | Claude wrote the questions within the project. This small study used v1.1.0 with GPU visual search. |
| Development comparison, 102 answerable questions | Extracting facts page by page before answering reduced correct answers from **38 to 31**. | The one-pass reader remained the default. |

Visual search also abstained less reliably than BM25 on unanswerable benchmark questions (120/198 versus 140/198 correct abstentions). The conversational interface has separate tests. The scores above describe earlier system versions. The demo backend has not been re-evaluated on those questions.

[Architecture](docs/architecture.md) · [Methodology](docs/methodology.md) · [Full results and limitations](docs/research_report.md) · [Performance](docs/performance.md)

## Run locally

Use Python 3.12 and a full Git clone. The launcher extracts the selected demo backend (v1.3.1, `7cd1d0f`) and adds the current interface and conversation layer. Shallow clones and source ZIPs may lack the required history.

```bash
git clone https://github.com/ROUSenghak/Multimodal-Document-Intelligence.git
cd Multimodal-Document-Intelligence
python3.12 -m venv .venv
.venv/bin/python -m pip install -c requirements/lock-2026-11-26.txt -e ".[llm,dev]" -r requirements/local.txt
VISUALDOC_LIVE=0 scripts/run_demo.sh
```

Open <http://127.0.0.1:8501> and upload [the fictional Harbor Works report](resources/demo/harbor_demo.pdf). Try “Which region has the longer bar in the distribution chart?” Offline mode finds pages and opens the viewer without generating an answer. The local installation uses keyword search by default.

For **paid answers**, [configure `OPENAI_API_KEY` in the environment](docs/local_mac.md#3-configure-optional) and restart with `VISUALDOC_LIVE=1 scripts/run_demo.sh`. Live mode sends questions and document excerpts to OpenAI. Use public documents. The default server spending limit is USD 1.00.

[Mac installation and sample filings](docs/local_mac.md) · [GPU setup](docs/ssp_cloud.md) · [Offline browser checks](tests/browser/README.md)

## Reproduce the work

- [Application code](src/visualdoc/) and [tests](tests/) cover retrieval, QA, the agent, calculator and interface. Run `env -u OPENAI_API_KEY VISUALDOC_LIVE=0 HF_HUB_OFFLINE=1 .venv/bin/python -m pytest -q`. First use may download the token vocabulary.
- [17 notebooks](notebooks/README.md) trace the experiments. Start with [visual retrieval](notebooks/04_visual_retrieval.ipynb), [held-out evaluation](notebooks/09_final_evaluation.ipynb) or [financial filings](notebooks/13_acceptance_evaluation.ipynb).
- [Experiment records](experiments/README.md) contain protocols, frozen replies, scores and checksums. The [reproduction guide](docs/reproducibility.md) identifies missing data and hardware requirements. The [decision record](docs/history/README.md) explains why the later calculator candidate remains unevaluated.

[Data and software notices](THIRD_PARTY_NOTICES.md) · [Contributor guidance](AGENTS.md)

Senghak ROU, ENSAE Paris — Institut Polytechnique de Paris
