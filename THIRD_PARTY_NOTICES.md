# Third-party material and provenance notes

This repository contains reference material and document samples whose terms
are separate from any future license chosen for the project code.

## Course labs

`archive/course_labs/` contains DeepLearning.AI course notebooks, helper
code, and lesson assets. Their inclusion here does not relicense them. Confirm
the applicable course terms before redistributing the repository.

Parts of `archive/course_labs/helper.py` cite LandingAI documentation and
the `landing-ai/ade-helper-scripts` repository as their source.

## Evaluation documents

Detailed provenance and current rights assessments are recorded in
`data/annotations/documents.csv`.

- `data/documents/ch2.pdf`: ENSAE course slides; redistribution rights remain
  unverified.
- `data/documents/scanned.pdf`: an EPA sample letter; likely a United States
  federal government work, but the original source URL is unknown.
- `data/documents/apple_10k.pdf`: Apple Form 10-K sourced from SEC filing
  material and also used by the course labs.

## External benchmarks

`data/external/` contains files from public Hugging Face datasets; see
`data/external/README.md`.

- MMLongBench-Doc (`yubo2333/MMLongBench-Doc`): data licensed CC BY-NC 4.0,
  research use only. The question table is committed; the PDFs are
  downloaded on demand and git-ignored (the one PDF committed earlier was
  removed from tracking on 2026-11-22; it remains in Git history).
- ViDoRe (`vidore/vidore_v3_finance_fr`): its `datasets` cache was committed
  before the ignore rules existed and removed from tracking on 2026-11-22
  (it remains in Git history); its licence terms have not been recorded here.
- OmniDocBench (`opendatalab/OmniDocBench`): no licence declared; its README
  states research use only, not for commercial use. The annotation file
  committed earlier was removed from tracking on 2026-11-22 (it remains in Git
  history); source revision, checksum and download command are in
  `data/external/README.md`.

- FinanceBench (Patronus AI, `github.com/patronus-ai/financebench`, commit
  `cc39aeb4`): the open-source sample's question and document metadata files are
  tracked in `data/external/financebench/` (CC BY-NC 4.0 per its Hugging Face
  card; the GitHub repository has no LICENSE file). Islam et al., "FinanceBench:
  A New Benchmark for Financial Question Answering", arXiv:2311.11944. The PDFs
  are third-party company filings, downloaded on demand and git-ignored.
- TAT-DQA (NExT++, `huggingface.co/datasets/next-tat/TAT-DQA`, revision
  `bc46208b`): the question and gold files are tracked in `data/external/tatdqa/`
  (CC BY 4.0). Zhu et al., "Towards Complex Document Understanding By Discrete
  Reasoning", ACM MM 2022. The document archives are downloaded on demand and
  git-ignored.

Do not add private, confidential, or rights-restricted documents to the
repository. A top-level project license should be added only after the owner
chooses one and confirms that it applies to project-authored code rather than
the third-party files listed here.

