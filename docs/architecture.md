# Architecture

VisualDoc answers questions about one PDF at a time. Page images are what the model reads. Page text supports keyword search and the checks on the answer. The reasons for these choices are in [methodology](methodology.md).

```mermaid
flowchart TD
    PDF[PDF] --> TXT["Page text<br/>(OCR for sparse or garbled text)"]
    PDF --> IDX["Page-image index<br/>(GPU only)"]
    Q[Question] --> RW["Follow-up rewritten as a full question"]
    RW --> S["Search: rank the pages"]
    TXT -->|keyword search| S
    IDX -->|visual search| S
    S --> TOP["Up to four pages, as images"]
    TOP --> B1["Quick answer<br/>one model call"]
    TOP --> AG["Deep analysis<br/>bounded agent"]
    AG <--> T["Search again, read pages,<br/>zoom, page text, calculator"]
    B1 --> C["Check pages, quotes and figures"]
    AG --> C
    TXT --> C
    C --> R["Reply with page citations"]
```

## The parts

| Step | What happens | Code |
|---|---|---|
| Open the PDF | Size and page count are checked. The text layer is read; pages with little or unreadable text go through Tesseract OCR. The result is cached by file content. | [documents.py](../src/visualdoc/documents.py) |
| Search | Visual search (ColQwen2) compares the question with an embedding of each page image. Without its index, keyword search (BM25) ranks the page text, and the app says which one was used. | [visual_index.py](../src/visualdoc/visual_index.py), [retrieval.py](../src/visualdoc/retrieval.py) |
| Quick answer | One call to a vision-language model (OpenAI `gpt-6-luna`) with the four best pages as images. The reply must follow a strict schema: answer, cited pages, and a quote for each page. | [pipeline.py](../src/visualdoc/pipeline.py), [answering.py](../src/visualdoc/answering.py) |
| Deep analysis | An agent using the same model starts from the same four pages and picks one tool per step. | [agent.py](../src/visualdoc/agent.py), [tools.py](../src/visualdoc/tools.py), [calculator.py](../src/visualdoc/calculator.py) |
| Checks | Citations, quotes and figures are compared with the pages. | [citations.py](../src/visualdoc/citations.py) |
| Follow-ups and wording | One text call before search and one after the answer. | [conversation.py](../src/visualdoc/conversation.py) |
| Application | Spending limits, caches, logs, and the Streamlit interface. | [app.py](../src/visualdoc/app.py), [streamlit_app.py](../src/visualdoc/streamlit_app.py) |

If a filing defines its own fiscal year, that sentence is added to the question. This can reduce errors when the filing’s fiscal year differs from the calendar year.

## How the agent works

At each step the model must call one tool: search the document, read up to four pages, get a page's text, zoom into a region, calculate, or finish. It decides from what it has seen: it searches again when a figure is missing, and calculates when the answer needs arithmetic. Limits are enforced in code: 8 model calls, 12 pages, 4 calculations, 45 seconds, and a cost limit per question. The last allowed call must finish.

For a tool-based calculation, the agent gives the calculator each figure as printed, with its unit, period, page and a quote. The calculator refuses a figure it cannot find on that page, and operands whose units, scales or periods do not fit together. It then computes with exact decimals.

## What the checks guarantee, and what they do not

| Check | Guarantees | Does not guarantee |
|---|---|---|
| Cited pages | Deep analysis cannot cite a page it has not read. In Quick answer such a page is labelled "not read". | That the page supports the answer. |
| Quotes | Each quote is compared with the page text, and the interface says whether it was found. | That the quote answers the question. A correct quote from a scanned page may not match its OCR text. |
| Figures | The figures of the answer are looked up in the text of the cited pages. Deep analysis warns when one is missing; Quick answer shows it only in the technical details. | That the figure comes from the right row, column or year. |
| Calculator | The operands are printed where the model says, and the arithmetic is right. | That they are the right operands. |
| Wording | The reply is compared with the answer it rewords. It is withheld, and the original answer shown, if it adds a figure, or drops one, or gives it another sign, year or measure. | The segment or region, the basis (reported or constant currency), or that the original answer is right. |

**These checks do not predict whether an answer is correct.** In one development experiment (E8), answers that passed the quote and figure checks were wrong more often (67%) than answers that failed them (39%). Many correct answers came from charts or scans whose text does not match. So the checks help a reader verify, and the application never uses them to call an answer right.

The most common error on financial reports is a real figure from the wrong year's column. It can pass every check. That is why each source opens on its page.

## Follow-up questions

"How did that compare with last year?" cannot be searched as it is. One text call rewrites it as a complete question, which then goes through the same search and reading as any other. The reader never sees earlier answers, so an early mistake is not used as evidence. If the rewrite fails, the message is searched as typed. This layer is covered by automated tests, not by a benchmark.

## Data and privacy

- The app listens on `127.0.0.1` only and has no login. Run it on your own machine or behind an authenticated proxy.
- Live mode sends the following to the OpenAI API: the question, images of the pages read, text from those pages when an answer is worded or the agent asks for it, up to three sentences in which the filing defines its fiscal year, the file name, and the last three exchanges for a follow-up. The PDF itself is not uploaded.
- Uploads, page text, indexes, cached replies and logs are stored in `data/cache/demo/`, which is git-ignored. They contain document content. Delete the folder to remove them.

## Versions

`scripts/run_demo.sh` always serves backend v1.3.1, extracted from commit `7cd1d0f`, with the current interface and conversation layer on top. A later calculator change (v1.4.0) is in `src/visualdoc/` but was never evaluated end to end, so the launcher keeps it out. Version records with file hashes are in [experiments/specs/](../experiments/specs/), and the tests check them.
