# Recorded demonstration · a verified financial calculation

**Historical model output** from the fiscal development evaluation, v1.3.0 agent, cell 30. This walkthrough works without API access. The selected application's v1.3.1 ingestion changes came later.

**Question.** By what percentage did Mattel's net income change from 2022 to 2023, rounded to one decimal?

**Recorded answer.** −45.6%. Open Mattel's 2023 Form 10-K at PDF page 53. The consolidated statements of operations give net income in thousands of dollars. Read the column headers before picking the operands.

![Consolidated statements of operations, Mattel 2023 Form 10-K, PDF page 53](demo_mattel_page53.png)

| Year ended December 31 | Net income, $ thousands |
|---|---:|
| 2022 | 393,913 |
| 2023 | 214,352 |

The percentage change is 100 × (214,352 − 393,913) / 393,913 = −45.6% rounded. The recorded agent searched, read pages twice, made two calculation attempts and finished. The first calculation was refused. The second passed, and the final reply cited page 53. The trace records six model calls, 51,734 prompt tokens, 489 completion tokens and 11.09 seconds elapsed. The charged upper bound was $0.012866. This example was selected to illustrate the workflow. Aggregate accuracy and refusal rates are in the research report.

To inspect the original record and verify its integrity from the repository root:

```bash
(cd experiments/frozen/fiscal_dev_v1 && sha256sum --quiet -c SHA256SUMS)
jq -c 'select(.event == "cell" and .n == 30)' experiments/frozen/fiscal_dev_v1/run.jsonl
```

[Recorded execution](../../experiments/frozen/fiscal_dev_v1/README.md) · [Filing source and digest](../../data/external/fiscal_dev/manifest.json) · [Live and offline demo guide](application.md)
