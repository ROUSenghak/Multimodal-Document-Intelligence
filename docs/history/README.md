# Research decisions and provenance

The [frozen protocols and results](../../experiments/README.md) take precedence
over these historical designs. The [research report](../research_report.md)
compares the plans with the experiments that ran.

| Stage | Technical record |
|---|---|
| Choosing B1 | [Evidence and population](baseline_consolidation_assessment.md), [E8 specification](../baseline_b1_specification.md), [validated baseline](validated_baseline_b1.md) |
| Testing alternatives | [Adaptive retrieval](e9_proposal.md), [held-out design](final_evaluation_specification.md), [agentic reader](e10_agentic_reader_proposal.md) |
| Financial evaluation | [Dataset overlap](financial_application_assessment.md), [v1.0 contract](v1_implementation_contract.md), [encoder parity and pilot](../PROGRESS.md) |

## Financial evaluation disclosure

On December 2, 2026, one coding agent displayed part of the protected U questions
and labels from the combined consolidation specification. A second agent read
truncated output from the same file. **U is no longer fully blind to the project
team.** No paid run followed. Exposed material must stay out of engineering and
tuning. Independent review of the exposure and explicit approval are required
before any paid comparison. A new evaluation set may be necessary. This incident
is separate from the completed MMLongBench-Doc evaluation.

[Notebook 16](../../notebooks/16_consolidation_evaluation.ipynb) completed a
development-only rehearsal of 320 cells using scripted replies (152 stand-ins,
96 paraphrase and 72 scan cells). Four negative tests detected interrupted,
incomplete or duplicated records. No accuracy or release decision follows.
The launcher remains on v1.3.1. The v1.4.0 calculator change lacks end-to-end
validation. See [reproduction](../reproducibility.md#financial-evaluation-and-consolidation).

## Earlier paths

Commit `66bb864` retains the full project log, the December validation record
including rehearsal hashes, early proposals and previous demo guides under
`docs/history/`. Older references to `docs/<name>.md` generally predate that
directory. The B1 specification and encoder parity record are at their original
paths because notebooks and code refer to them there.

The prototype extraction notebook and original E0 notebooks 14 and 15 were
under `archive/notebooks/prototypes/` and `archive/notebooks/project_v1/`
at that commit. They explain references in the parser and the
[E0 provenance record](../../experiments/frozen/mmlongbench_doc/README.md).
The numbered [research notebooks](../../notebooks/README.md) supersede them.
No current stage imports the archive.
