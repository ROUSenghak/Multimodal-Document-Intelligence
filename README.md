# VisualDoc

VisualDoc answers questions about financial reports and shows where each answer comes from. Ask a question in plain language, get a short answer, and click its source to see the passage highlighted on the page.

[![VisualDoc answering a question about Mattel's 2024 results: the answer with its calculation on the left, the highlighted table row in the report on the right](docs/assets/images/visualdoc_interface.png)](docs/assets/images/visualdoc_interface.png)

## Demo

The screenshot shows a real answer from the running application. It took North American sales from page 19 of an earnings release and total sales from page 5, then calculated the share.

More views: [a figure read from a table](docs/assets/images/visualdoc_citations.png) · [a calculation across pages](docs/assets/images/visualdoc_deep_analysis.png). The 96-second demo video is built from the same recording: [script, subtitles and how to rebuild it](demo/README.md).

## Why VisualDoc?

The figures that matter in a financial report sit in tables, charts and sometimes scanned pages. Text extraction often breaks that layout, and a number moved to the next column is a different year. An answer is also hard to trust when you cannot see where it came from.

So VisualDoc reads the pages as images, as a person would, and links each answer to its pages.

## What it does

- **Quick answer** finds the four most relevant pages and reads them once.
- **Deep analysis** can search again, open more pages, zoom in and use a calculator. It is slower, and made for questions that need several figures.
- **Follow-up questions** work without repeating the context.
- **Sources** open on the cited page, with the supporting passage highlighted when it can be located.
- **Missing information** is reported as not found. This works often, not always: see [Results](#results).

## How it works

```mermaid
flowchart LR
    A[PDF and question] --> B[Find the<br/>relevant pages]
    B --> C[A vision-language model<br/>reads the page images]
    C --> D[Check quotes and<br/>figures against the pages]
    D --> E[Answer with<br/>page citations]
    C -. Deep analysis .-> B
```

Pages are found by visual search, which compares the question with an image of each page, or by keyword search when there is no GPU. The model's answer must name its pages and quote them. The application then looks for those quotes on the pages and shows the result. Calculations are done in code, not by the model. [Architecture](docs/architecture.md)

**Built with** Python, PyMuPDF and Tesseract (PDF and OCR), ColQwen2 (visual search), BM25 (keyword search), OpenAI `gpt-6-luna` (reading and the agent) and Streamlit (interface).

## Results

| Evaluation | Compared | Result |
|---|---|---|
| **Public benchmark**, many document types (MMLongBench-Doc, 674 questions on 110 documents not used in development) | Keyword search, then visual search, with the same reader | Accuracy **30.9% → 42.7%** (+11.9 points) |
| **Financial reports** (60 questions on 5 company filings not used in development) | Quick answer, then Deep analysis | Correct answers **29 → 42 of 60** · Median time **1.79 s → 5.13 s** |

These are two separate tests and their numbers should not be compared. Some caution is needed:

- On the benchmark's 77 questions from financial reports, visual search gained only 2.6 points.
- The 60 financial questions were written by an AI model inside the project, not by an outside expert.
- Both tests used visual search on a GPU; a laptop uses keyword search. The 60 questions were run with version 1.1.0, and the launcher serves 1.3.1.
- On the benchmark, an answer that is a partly right list counts as correct.
- When the benchmark document held no answer, the system said so in 61% of cases (120 of 198).

The model replies behind every number are stored in the repository. [Full evaluation, with two more financial benchmarks](docs/evaluation.md)

## What we learned

- **Finding the right page matters as much as reading it.** With the same reader, better search alone gave 80 more correct answers out of 674.
- **More steps are not always better.** Extracting facts page by page before answering took correct answers from 38 down to 31 of 102. Adding extracted text to the images did not help. Reading more pages when search looked uncertain gained 2 points on the benchmark, less than the 5 we had asked for in advance.
- **An agent is a trade-off.** It finds more evidence, but it is slower and sometimes loses an answer the simple reader had right. So it is an option, not the default.
- **A citation is not proof.** The most common error on financial reports is a real number from the wrong year. The checks cannot catch it. A person looking at the highlighted page can.

[Why we made each choice](docs/methodology.md)

## Getting started

You need Python 3.12, git and about 1 GB of disk. These steps were tested on an Apple-silicon Mac with 8 GB of memory. Linux with a GPU has its [own guide](docs/ssp_cloud.md). Windows has not been tested.

```bash
git clone https://github.com/ROUSenghak/Multimodal-Document-Intelligence.git
cd Multimodal-Document-Intelligence
python3.12 -m venv .venv
.venv/bin/python -m pip install -c requirements/lock-2026-11-26.txt -e ".[llm,dev]" -r requirements/local.txt
```

Keep the full history (no `--depth 1`): the launcher extracts a fixed version of the application from it.

**Run it.** Answers come from the OpenAI API, which is paid: in our runs, less than a tenth of a US cent for a quick answer and one to two cents for Deep analysis. The server stops at a spending limit, USD 1.00 by default.

```bash
export OPENAI_API_KEY="your-key"
VISUALDOC_LIVE=1 scripts/run_demo.sh
```

Open <http://127.0.0.1:8501>, upload `resources/demo/harbor_demo.pdf` (a fictional five-page report) or any English PDF up to 200 pages, and ask a question. To use the public filings from the demo, [download them with one command](docs/local_mac.md#3-configure-optional).

**Without a key**, `VISUALDOC_LIVE=0 scripts/run_demo.sh` opens documents and finds pages, but does not answer.

**Run the tests.** They need no key and no network:

```bash
env -u OPENAI_API_KEY HF_HUB_OFFLINE=1 .venv/bin/python -m pytest -q
```

| Optional part | What it needs |
|---|---|
| Visual search | A CUDA GPU, or about 6 GB of disk and 20 minutes per 100 pages on an Apple-silicon Mac |
| Research notebooks | `requirements.txt`, and for some steps benchmark PDFs or cached files that are not in Git ([reproduction](docs/reproducibility.md)) |

## Repository structure

```text
src/visualdoc/    the application
scripts/, tools/  launcher, GPU server start-up script
notebooks/        the experiments, in order, with their saved results
experiments/      protocols, frozen results and checksums
docs/             architecture, methodology, evaluation, setup
demo/             video script, recorder and build
tests/            automated tests; tests/browser/ drives the interface
data/, resources/ sample documents, benchmark questions, OCR model
archive/          earlier prototypes and course exercises, kept for reference
```

## Limitations and future work

- Answers that need several pages are the weakest point: accuracy on the benchmark falls from 54% when one page is enough to 13% when four or more are needed.
- It can pick the right row and the wrong year. Check the highlighted page before using a figure.
- It handles one English document at a time. Accuracy on scanned financial reports has not been measured.
- Live answers send your questions and parts of the document to OpenAI. Do not use confidential documents.

Next, we would collect financial questions written by people outside the project, then work on finding all the pages an answer needs.

## Documentation

- [Architecture](docs/architecture.md): how the parts fit, and what the checks can and cannot guarantee
- [Methodology](docs/methodology.md): why each choice was made, including what failed
- [Evaluation](docs/evaluation.md): results, trade-offs and limitations
- [Notebooks](notebooks/README.md): the experiments one by one
- [Research report](docs/research_report.md): the complete technical account
- [Setup on a Mac](docs/local_mac.md) · [Setup on a GPU server](docs/ssp_cloud.md) · [Reproduction](docs/reproducibility.md) · [Performance](docs/performance.md)
- [Third-party material](THIRD_PARTY_NOTICES.md) · [Project history](docs/history/README.md)

## Author

Senghak ROU, ENSAE Paris — Institut Polytechnique de Paris
