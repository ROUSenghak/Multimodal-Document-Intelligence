# Human review requested (the owner, or a person independent of the system)

These label sets were written by Claude, the agent that also built the system. They need a person's check before any published claim.

## 1. `acceptance_v1_review.csv`

The 60 acceptance questions, their gold answers and their evidence pages, frozen in `experiments/frozen/acceptance_v1/`.

1. Open each filing from its URL. The page numbers are 1-based PDF pages.
2. Fill `verdict`:
   - `ok`: the gold answer is right;
   - `wrong_gold`: the gold answer is wrong (give the right answer in `comment`);
   - `ambiguous`: more than one answer is defensible.
3. Do not edit the frozen package. Save the filled sheet next to this file.
4. The analysis cell of notebook 13 can then report a sensitivity analysis beside the frozen result.

A point already noted: `bjs-05` (gas stations). The filing prints 186 at fiscal year end and 189 "as of the date of this filing". The question asks for the fiscal year end.

## 2. FinanceBench labels of fin_eval_v1

`experiments/frozen/fin_eval_v1_labels/owner_labels.csv` holds 138 blind labels with a one-line reason each. They were written by Claude at the owner's request (deviation D4).

The procedure is in that package's README:
1. Save a reviewed copy of the labels.
2. Rerun the evaluation cell offline.
3. Freeze the result beside the existing package, never in place.
