# Contributing to VisualDoc

Keep this file at the repository root. Notebook 12 and the frozen E9 audit use it
to locate or validate a checkout. See the [notebook guide](notebooks/README.md),
[research report](docs/research_report.md) and [reproduction guide](docs/reproducibility.md).

## Research workflow

- Develop experiments in the numbered notebooks. Extend the relevant stage or give
  a distinct new stage the next number. Implement methods visibly in small cells.
- State the question, assumptions, inputs, outputs and next step. Include validation,
  a failure case or limitation, results and interpretation. Use a fresh
  `visualdoc-venv` kernel. Exchange files through `data/processed/`,
  `data/cache/` and `experiments/`. Explain any missing prerequisites.
- Import the application only where the experiment measures it. Keep independent
  constructions and parity checks. Examples include E4, E8 and the guarded financial
  evaluations. Keep the historical parser and regression tests intact.
- Keep application changes separate from experimental conditions. The launcher
  extracts v1.3.1 from `7cd1d0f` and overlays the current interface and conversation
  layer. Preserve the full history and tags. Record changes to pinned modules
  as new conditions. Discuss scope extensions before adding modules or frameworks.

## Experimental integrity

- Preserve frozen files, checksums, historical verdicts and protocol deviations.
  Write new outputs to `experiments/runs/`. Record any change in data revision,
  sample, seeds, OCR, ranking, pages, prompts, model, device or scoring.
  For model aliases, record the served model and fingerprint per call.
  A change in either defines a new condition. Stored replies define the original run.
- The MMLongBench-Doc pool outside the 20 development documents was used once
  on 2026-11-26. Report it only. Never tune, select, perform new item-level
  analysis or repeat paid evaluation on it. Record further access in the
  [ledger](experiments/test_pool_ledger.md). Use development data or a new
  benchmark. Observe the [separate financial exposure disclosure](docs/history/README.md).
- S-v1 (notebook 03, cell `f653d232`, correct if score > 0) decides historical
  MMLongBench-Doc verdicts. Also report S-v2 with the frozen blind judgments
  from notebook 07 and the corresponding later packages. Retain the labels,
  exclude unsure cases from point estimates and paired contrasts, and report
  both sensitivity extremes. Financial evaluations have separate scoring protocols.
- Default to offline or replay. Every paid stage needs explicit approval and a
  budget. Never disclose credentials. Mock replies test interfaces only.
- Validate notebook JSON, run applicable stages in order from fresh kernels,
  inspect rendered outputs and run pytest. Explain discrepancies and missing
  inputs. Preserve regression assertions and saved historical evidence.
