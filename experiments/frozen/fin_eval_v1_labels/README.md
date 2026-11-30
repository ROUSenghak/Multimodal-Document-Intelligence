# fin_eval_v1: FinanceBench blind labels and the labelled results

This package completes `experiments/frozen/fin_eval_v1/`, which stays unchanged.

- **What it holds:**
  - the 138 blind labels and their rubric;
  - the evaluation tables recomputed with those labels: no API call, the frozen evaluation cell unchanged;
  - a sensitivity analysis on the one judgment rule most likely to move the result.
- **Labeller: Claude (claude-opus-5-5), at the owner's request** on 2026-11-30, in place of the owner. This is deviation **D4** (`experiments/specs/fin_eval_v1_deviations.md`).
- **How blindness was kept:**
  - the rubric (`labelling_rubric.md`) was written before reading the queue, and clarified after reading it but before any label;
  - labels were assigned from the queue (question, reference, reply), which shows no arm;
  - the item-to-arm mapping was not opened while labelling;
  - seven disputed items were checked against the source filings.
- **Not fully independent.** The labeller also built and ran the system. The owner can review `owner_labels.csv`, where every label has a one-line reason. Changing a label and rerunning the evaluation cell gives new tables.

## Labels

138 items: **87 correct, 47 wrong, 4 unsure**.

**unsure** items (excluded from the point estimate; shown in the bounds):
- **00585:** the filing prints Boeing's effective tax rates as (0.6) % and 14.8 %; the reference inverts the signs.
- **00799:** the quick-ratio direction is right, but the reply uses a different definition.
- **02419** (2 replies): the reference says Pfizer is "spinning off Upjohn" as of Q2 2023, but that separation was completed in 2020.

**Source checks.** These changed or confirmed labels:
- **00822:** the filing shows 16,105,005 votes against Richard A. Johnson, matching the reference. Every reply misread 1,105,005 and named Feldman, so all are wrong.
- **00460:** the replies' 930 → 907 is the Best Buy-brand row of the reference's own table (total 982 → 969), so they are correct.
- **00494:** the filing says 777X production resumes in 2023, matching the reference. Every reply misses or contradicts this, so all are wrong.

## FinanceBench results (108 questions)

| | B1 | AGa | AGb |
|---|---:|---:|---:|
| correct / wrong / abstained / unsure | 37 / 24 / 47 / 0 | 56 / 35 / 16 / 1 | 59 / 33 / 13 / 3 |
| **accuracy** [95 % company-cluster CI] | **34.3 %** [24.0, 44.5] | **52.3 %** [44.1, 59.8] | **56.2 %** [45.2, 66.1] |
| bounds (unsure all wrong … all correct) | 34.3 % | 51.9 … 52.8 % | 54.6 … 57.4 % |
| incorrect-answer rate | 22.2 % | 32.4 % | 30.6 % |
| abstention rate | 43.5 % | 14.8 % | 12.0 % |
| evidence recall of pages seen | 0.452 | 0.832 | 0.832 |

| Contrast (questions with no unsure item) | Δ [95 % CI] | sign-flip p | fixed / broken |
|---|---:|---:|---:|
| **AG − B1 (primary)**, n = 105 | **+19.5 pts** [+12.7, +26.9] | 1e-4 | 19 / 3 (both replicates) |
| AGa − B1, n = 107 | +17.8 [+10.2, +26.2] | 5e-4 | 25 / 6 |
| AGb − B1, n = 105 | +21.0 [+13.9, +28.3] | 1e-4 | 25 / 3 |

AGa and AGb agree on 85.7 % of questions.

**Reading.**
- **The agent answers far more often.** Abstention falls from 43.5 % to 12–15 %, and the added answers are mostly right.
- **The agent also gives more wrong answers:** 32 % vs 22 %. A reviewer must still check its answers, the human-supervised setting the contract assumes.

## Sensitivity: rule 2 (bare figure without a verdict = wrong)

Six queue items answer a yes/no question with only the reference's own figure (e.g. "0.54" for "Does Verizon have a healthy quick ratio?"). Counting those six as correct changes the results as follows:

| | strict rule 2 (reported) | lenient |
|---|---:|---:|
| AGa / AGb accuracy | 52.3 % / 56.2 % | 56.1 % / 60.0 % |
| B1 accuracy | 34.3 % | 34.3 % |
| AG − B1 | +19.5 pts [+12.7, +26.9] | +23.3 pts [+15.0, +32.0] |

All six are agent replies, so the reported, strict figure is the conservative one for the agent.

## Files

| Path | Content |
|---|---|
| `labelling_rubric.md` | the rules, written before labelling, and their clarifications |
| `owner_labels.csv` | item_id, label, one-line reason |
| `owner_queue_labelled.csv` | the blind queue with the labels filled; same items and order as the unlabelled queue |
| `eval/` | all tables recomputed with the labels (TAT-DQA rows are unchanged) |
| `sensitivity_rule2/` | summary and contrasts with the six bare-figure items counted correct |
| `executed/11_labelled_eval.ipynb` | notebook 11 as executed offline for these tables |
| `SHA256SUMS` | checksums |
