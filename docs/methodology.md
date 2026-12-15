# Methodology

How each part of VisualDoc was chosen. The numbers are summarized in [evaluation](evaluation.md), and the full account with every caveat is the [research report](research_report.md).

## How we worked

We started from one question: should the model read the extracted text of a page, or its image? Paired experiments compared systems on the same questions. Some interventions, including extraction before answering, changed several steps at once.

- **Rules first.** From the second experiment on, the questions, metric, budget and decision rule were written down before any paid call.
- **Development and test kept apart.** 20 documents shaped the design. The main result was then measured once, on 110 documents that had never been used.
- **Paired comparisons.** We count answers fixed and answers broken. Intervals for the benchmark experiments treat each document, not each question, as the independent unit.
- **Frozen evidence.** Requests, replies and scores are stored with checksums in [experiments/frozen/](../experiments/frozen/). The notebooks recompute the results from them without calling a model.

## Why read page images?

Text extraction loses layout, and layout carries meaning in a financial table: the same number under another column is another year. With the correct pages supplied at 768 pixels, the model answered 17 of 37 questions from images and 13 from text. Combining text and images produced 16 correct answers. The comparison alone cannot isolate the effect of OCR errors.

At the first, lower resolution (512 pixels), images were no better than text on the pages search had found (7 of 40 each). Resolution mattered: 768 pixels took the same model from 10 to 16 of 37.

## Why visual search, and why keep keyword search?

Keyword search needs the words to match and the text to be readable. Charts, scans and paraphrased questions break both assumptions. ColQwen2 embeds the image of each page and compares it with the question directly.

Keyword search (BM25) was the baseline because it is simple, strong and free. Visual search had to beat it with the same reader and the same number of pages. It did, on development documents and then on the held-out ones.

Keyword search is still in the product, as the fallback when there is no GPU or no index. On long financial filings it is not clearly worse: in a small development diagnostic on 66 questions it put the right page in the top four 21 times, and visual search 15 times.

## Why one model call by default?

We tested more elaborate designs, and most did not earn their cost:

| Idea | Result | Decision |
|---|---|---|
| Extract facts page by page, then answer from them | 31 of 102 correct, against 38. Visual details were lost in the extraction. | Rejected |
| A different open model (Qwen3-VL-8B) | 15 of 37, against 16: a tie | Not adopted |
| Page image plus its OCR text | 16 of 37, against 17 | Not adopted |
| Read more pages when search looks uncertain | 46–47 of 102, against 44, below the 5 points required in advance. Later +2.1 points on the held-out benchmark. | Not adopted |
| An agent that searches and reads in steps | 53 of 102, against 45, but it broke 5 to 9 answers that were right. It failed the rule set in advance. | Optional mode only |

## Why is Deep analysis optional?

The agent helps most when the first four pages miss something, or when the answer needs a calculation. It is also slower, costs more, gives different answers from run to run, and sometimes loses an answer the single call had right. On one benchmark it also gave wrong answers more often, because it abstained less. So the quick mode is the default, and the user chooses when a question deserves more work.

## Why a calculator?

A deterministic calculator makes the arithmetic reproducible. Each operand has a page and quote so a reader can check whether the model chose the correct number, period and unit.

## How the main limits showed up

- **Evidence spread over pages.** Accuracy falls from 54% when one page is enough to 13% when four or more are needed. Four pages often cannot hold everything, and search rarely ranks every needed page first.
- **The wrong year.** About half of the wrong answers on the five unseen filings came from the previous year's column. Adding the filing's own fiscal-year definition helped on development filings (the agent went from 6 to 11 correct of 15 at-risk questions), but it did not remove the problem.
- **Counting and charts.** In the early experiments, counting items, combining values and reading charts failed at both image resolutions.

## Who wrote the questions

The public benchmarks come with their own questions. The 60 questions on the five unseen filings, and the fiscal-year questions, were written by an AI model (Claude) inside the project. It also judged the unclear FinanceBench answers. The unclear answers of the main benchmark were judged by the author, without knowing which system gave them. Independent, human-written financial questions are the most important missing piece of evidence.
