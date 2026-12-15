# VisualDoc · project brief

**Problem.** Financial reports are long, and the figures that matter sit in tables, charts and scanned pages. Text extraction often scrambles that layout, so a chatbot built on extracted text can quote the wrong column. An analyst also needs to check an answer, not just read it.

**What we built.** A local web app for financial PDFs. You ask questions in a conversation and get answers whose page citations open the page with the quote highlighted. *Quick answer* has a vision-language model read the four most relevant page images once. *Deep analysis* is a bounded agent that searches, reads more pages, zooms in and uses a calculator. Cited pages must be among those read, each quote is searched for on its page and the result is shown, and the app says when the pages do not contain the answer.

**Technical choices.** We read page images, not extracted text, after controlled comparisons. Pages are found by ColQwen2 visual retrieval on a GPU, or by BM25 keyword search on a laptop. Arithmetic is done in code, not by the model. New for the product, a conversation layer rewrites follow-ups into standalone questions before search. It writes plain-language replies; rule checks withhold a reply whose figures are not in the evidence or that changes a verified figure's sign, year or measure, and the verified answer is shown instead.

**Evaluation.** Eleven experiments on the MMLongBench-Doc benchmark, pre-registered from the second, with negative results reported. On 674 held-out questions, visual retrieval beat keyword retrieval by 11.9 points (accuracy 42.7%), though by only 2.6 points on financial reports. Extract-then-answer, a stronger open model and adaptive page counts did not help in development. On 60 questions from five independent filings, the agent answered 42 correctly and the one-pass reader 29, at about three times the latency.

**Limits and next steps.** The financial questions were drafted inside the project by an AI model, and the sample is small. Evidence supply is the main limit: held-out accuracy falls from 54% for one-page answers to 13% when four or more pages are needed. The conversation layer is tested with unit and mocked-API tests and checked by hand before a demo, not on a benchmark. Next: an independently written test set, follow-up evaluation, multi-page retrieval.

[Repository](https://github.com/ROUSenghak/Multimodal-Document-Intelligence) · Demo video: *add link after recording* · [Demo guide](demo.md) · [Research report](research_report.md)
