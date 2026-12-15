# Third-party material and provenance

The following sources have their own terms. This repository does not grant
rights to third-party material. No project-wide software licence has been selected.

## OCR and demo assets

- `resources/tessdata/eng.traineddata` matches the English model from
  [Tesseract tessdata_fast](https://github.com/tesseract-ocr/tessdata_fast).
  The [Apache 2.0 licence](resources/tessdata/LICENSE) accompanies the model.
- The [demo](demo/README.md) shows excerpts from Mattel’s public Q4 2024 earnings
  release. The [filing manifest](data/external/independent_filings/manifest.json)
  records the documents, source URLs and hashes. The voice is synthetic
  (OpenAI text-to-speech). The Harbor Works report and regression PDFs are fictional.
- The application uses PyMuPDF, Streamlit and other packages under their own
  licences. The optional ColQwen2 weights are downloaded separately.

## Historical educational resources and samples

Earlier commits include DeepLearning.AI labs, helper code and lesson assets.
The helper cites LandingAI documentation and `landing-ai/ade-helper-scripts`.
The labs and three [historical samples](data/documents/README.md) are excluded
from the current checkout. Git history still contains them.

- `ch2.pdf` contains ENSAE course slides. Redistribution rights are unverified.
- `scanned.pdf` is an EPA sample letter. The original source URL is unknown.
- `apple_10k.pdf` is a copy of Apple’s 2023 SEC filing distributed with course materials.

Do not assume that access to a course or public filing grants redistribution
rights. Check terms before sharing copies or republishing project history.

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

The [methodology](docs/methodology.md#who-wrote-the-questions) identifies
AI-authored questions and the separate AI and human adjudications. The
[financial protocol deviations](experiments/specs/fin_eval_v1_deviations.md)
explain the change of judge. Frozen records contain benchmark text and
model replies. Review source terms before reusing them.
