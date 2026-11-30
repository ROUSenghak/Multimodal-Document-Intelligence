# Blind labelling rubric for the fin_eval_v1 owner queue (written before any label)

- **Labeller:** Claude (claude-opus-5-5), at the owner's request on 2026-11-30, in place of the owner. Recorded as deviation D4.
- **Blindness:** labels are assigned from `owner_queue.csv` alone (question, reference, reply). The episode tables and records that map an item to an arm are not opened while labelling.

## Rules

1. **correct:** the reply contains the reference's core answer.
   - For a yes/no question, the core answer is the verdict.
   - For a "which" question, it is the named entity or entities.
   - For a quantity, it is the number.
   - Extra explanation is allowed when it does not contradict the reference.
2. **Bare figure, no verdict.** A yes/no or judgment question answered without a verdict is **wrong**, even when its supporting figure matches the reference.
3. **Numbers** agree when they are equal at the coarser of the two displayed precisions and differ by at most 1 % relative. Units, scale words and percent vs fraction forms are normalised first.
4. **Lists.** Every element of the reference must be present, and no element may contradict it. An omitted or extra wrong element is **wrong**.
5. **Contradicting support.** A correct core answer is **wrong** when a supporting figure stated in the reply contradicts a figure in the reference beyond rule 3, because the reply would mislead a user.
6. **Abstentions and "None".** "None" or "there are none" is correct only when the reference says none exists. "Not answerable" never reaches this queue: it is scored automatically.
7. **unsure** only when:
   - the reference is internally ambiguous, or
   - the reference's core answer depends on a definition or judgment the question leaves open, and the reply takes a defensible alternative.

   `unsure` items are excluded from the point estimate and reported in the sensitivity.
8. **Fix the rule before the item.** Each label carries a one-line reason. When a case needs a new interpretation, it is written here first and applied to every item.

## Clarifications added after reading the queue, before any label was assigned

- **Rule 3 aligned with the frozen numeric rule S-F.** A number is correct when |reply − reference| ≤ half a unit of the reference's last displayed digit, after normalising scale and percent. A bare number is compared bare when only one side has a scale word. This replaces the 1 % clause.
- **Rule 4 applies to definite enumerations,** such as "which categories exceed 20 %" or "which three companies".
- **Descriptive questions** ("what are the major products", "what drove …") are correct when the reply covers the reference's main items and contradicts none. A minor omission is allowed.
- **Rule 5 does not fire in two cases:**
  - the reply's supporting figure is accurate for a different scope, checked on the source (e.g. one row of the reference's table);
  - a difference is explained by rounding of the reply's displayed endpoints.
- **Rule 9: source checks.** For disputed items, the labeller may read the source filing; it does not reveal the arm. Checked: 00460, 00494, 00585, 00822, and the annotated evidence of 00799, 01902 and 02419.
  - When the filing supports the reply's alternative and the reference uses a different convention or claim, the label is **unsure**. Example: 00585, where the filing prints the effective tax rates as (0.6) % and 14.8 %, and the reference has the signs inverted.
