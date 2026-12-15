# Demonstration · Mattel Q4 2024 results

A two-minute demonstration of VisualDoc on a real, public financial document: Mattel's fourth-quarter and full-year 2024 earnings release (20 pages, digital text, several financial tables). The filing is one of the sample documents. Its source URL and SHA-256 are in the [filing manifest](../data/external/independent_filings/manifest.json). [Download step](local_mac.md#3-configure-optional)

## 1. Rehearse with real answers before recording

The live reader is paid. The whole rehearsal stays under the USD 0.10 ceiling, and a typical run should cost a few cents. Export the key from the Keychain, never from a file ([key setup](local_mac.md#3-configure-optional)):

```bash
export OPENAI_API_KEY="$(security find-generic-password -a "$USER" -s visualdoc-openai -w)"
PDF=data/external/independent_filings/pdfs/mattel_2024_q4_release.pdf
scripts/run_demo.sh rehearse "$PDF" --live \
  "What were Mattel's fourth-quarter 2024 net sales?" \
  "How did that compare with the prior-year quarter?" \
  "What is Mattel's 2025 guidance for adjusted EPS?" \
  "deep: What share of full-year 2024 net sales came from North America?" \
  "What was Mattel's share price at the end of 2024?"
```

`rehearse` runs one conversation through the same code the browser uses: the follow-up rewrite, the Quick or Deep reader, the checks and the reply. It prints, for each turn, the question as searched, the verified answer, the cited pages, whether each quote was found on its page, the plain-language reply (or why it was withheld), the time and the charged upper bound. Compare every line with the table below. Replace a question that fails rather than editing an answer.

Stop the browser app before rehearsing: both write to the same cache under `data/cache/demo/`. `rehearse` has its own spend ledger (`--ceiling`, default USD 0.10), separate from the browser's session budget.

Quick-answer readings and the conversation's rewrite and reply calls are cached. In local mode, when the same questions are asked in the same order in the browser afterwards, those turns show the same real replies, labelled **cached reply, no charge**. Two exceptions: Deep analysis is never cached, so question 4 calls the model again and its answer may differ; and a follow-up is replayed only when the reply before it was too. `rehearse` always uses keyword search; on a GPU server the browser uses visual retrieval, reads other pages and makes fresh calls. Delete `data/cache/demo/replies_live_*.jsonl` and `data/cache/demo/conversation_*.jsonl` to force fresh calls.

## 2. The sequence

Start the application in live mode, select **Mattel · Q4 2024 results** and keep **Conversational replies** on (Settings).

```bash
VISUALDOC_LIVE=1 VISUALDOC_SESSION_CEILING_USD=0.25 scripts/run_demo.sh
```

| # | Type in the chat | Mode | What the document says (checked against the PDF) | What to show |
|---|---|---|---|---|
| 1 | What were Mattel's fourth-quarter 2024 net sales? | Quick answer | **$1,646 million**, up 2% as reported and 3% in constant currency (p. 1 highlights; p. 2). The income statement gives $1,646.4 million (p. 12). | Click the source chip. The viewer opens the page with the quote highlighted. |
| 2 | How did that compare with the prior-year quarter? | Quick answer | **Up 2% as reported, 3% in constant currency**, versus the fourth quarter of 2023 (pp. 1, 2). | Open **Evidence**: "Follow-up searched as: …" shows the rewritten question. |
| 3 | What is Mattel's 2025 guidance for adjusted EPS? | Quick answer | **$1.66 to $1.72**, against $1.62 actual for 2024 (p. 5, guidance table). | The answer comes from a table read as an image. |
| 4 | What share of full-year 2024 net sales came from North America? | Deep analysis | North America $3,168.1 million (p. 19) ÷ worldwide $5,379.5 million (pp. 12, 18) = **58.9%**. With the rounded $5,380 million (pp. 1, 5) the result is also 58.9%. | The calculation line and, under **Evidence**, the calculator's operands with their pages. |
| 5 | What was Mattel's share price at the end of 2024? | Quick answer | **Not in the document.** No share or stock price appears on any page. | The reply says it could not find this, instead of guessing. |

In local mode on a Mac, pages are found by keyword search (BM25). Keyword search over the extracted text puts the supporting page in the four pages read for every question above: pp. 2, 4, 5, 1 for question 1; 2, 9, 1, 8 for the rewritten question 2; 5, 2, 1, 8 for question 3; 2, 3, 19, 1 for question 4. Visual page search needs the ColQwen2 checkpoint, on a GPU server ([Onyxia](ssp_cloud.md)) or with the [optional Apple-silicon install](local_mac.md#optional-visual-retrieval-on-the-mac). Do not describe the keyword-search demo as visual retrieval.

**Rehearsal of 2026-12-15 (live, keyword search, USD 0.040 in all).** The earlier question 1, "What were Mattel's net sales for the full year 2024?", gave the right figure ($5,380 million, p. 5) but its reply called it "reported on a constant-currency basis": the figure sits in the guidance table's "Net Sales (Constant Currency)" row, under FY2024 Actual. The reply check does not test the basis, so it passed. The follow-up "How did that compare with 2023?" was searched as a full-year comparison, keyword search missed p. 2, and the reader abstained. Both were replaced by the fourth-quarter questions above, whose answers matched the PDF, as did questions 3 to 5.

**Optional, for scanned pages.** Upload the fictional [Harbor Works filing](../resources/demo/harbor_demo.pdf) and ask "Which region has the longer bar in the distribution chart?" (p. 3 is a scanned chart: the answer is Atlantic). Switching documents also shows that each document keeps its own conversation.

## 3. If the live demo is unreliable

- **Network or API failure during recording:** the turn shows a plain error and a **Try again** button. The earlier answers remain on screen.
- **A question gives a wrong or withheld answer in rehearsal:** drop it, or use the backup question "Which product category had the largest worldwide gross billings in 2024?" (Dolls, $2,200 million, p. 4; Vehicles $1,791 million, p. 4). Rehearse it first.
- **No reliable connection on the day:** record the rehearsed run in advance and label the video "recorded run of the live application". Never present the offline mode as an answer. Offline mode says **Offline mode: no answer generated** on every turn.

## 4. Spoken script (about 115 seconds, 300 words)

> **[Mattel release open, empty conversation]**
> The idea came from a simple problem. Financial reports are long, and the numbers people care about sit in tables, charts and sometimes scanned pages. Most PDF chatbots read the extracted text, and that text often loses the table structure. We wanted an assistant that reads the pages themselves and always shows where an answer comes from.
>
> **[Ask 1, click the source chip]**
> This is Mattel's full-year results release. I'll ask for 2024 net sales. VisualDoc finds the most relevant pages, a vision-language model reads them as images, and we look for each quote on the page it cites. Clicking the source opens the page with the evidence highlighted. On this laptop the pages are found by keyword search; the visual retriever we evaluated needs a GPU.
>
> **[Ask 2, open Evidence]**
> I can follow up: "How did that compare with 2023?" It turns that into a full question before searching. Earlier answers are never used as evidence.
>
> **[Switch to Deep analysis, ask 4]**
> For calculations we use Deep analysis. An agent searches further, reads more pages, and passes the figures to a calculator in code, so the model never does the arithmetic. Here it takes North America sales from one table and total sales from another.
>
> **[Ask 5]**
> And when the document doesn't say, it tells you instead of guessing.
>
> **[Back to the conversation]**
> We tested each idea before keeping it. On 674 held-out benchmark questions, searching page images instead of text added about twelve points of accuracy, though least on financial reports. Extracting every page before answering made things worse, so we dropped it. On sixty questions from five real filings, the agent got 42 right against 29. It's slower, so it's an option, not the default.
>
> If we continued, we'd get a test set written by people outside the project, since ours were drafted inside the project by an AI model. And we'd work on retrieval: the biggest limit we measured is finding every page an answer needs.

*On a GPU server, replace the laptop sentence with: "Pages are found by a visual retriever that searches the page images."*

Every figure in the script is from the project's frozen records: the held-out comparison of visual and keyword retrieval (+11.9 points, 674 questions, [research report §1](research_report.md#1-summary); smallest on financial reports, +2.6 points, §9.3), the extract-then-answer regression (E7), and the five-filing acceptance run (B1 29/60, agent 42/60, [§13](research_report.md#13-financial-questions-and-the-application-decision)).
