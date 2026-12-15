# Encoder parity and financial pilot

Some historical specifications and code refer to this path for the measurements
below. The [research report](research_report.md) covers the full experiment sequence.

## Encoder comparisons on development data

The reference is the E5 Apple M1 encoder. The parity criterion required equal
top-four page sets on at least 90% of 118 questions and a recall difference
within 0.02. The experiments changed different parts of the encoder.

| Condition | Equal top-four sets | Recall@4 | Decision |
|---|---:|---:|---|
| E5 reference | 118/118 | 0.7259 | Reference |
| E10 CPU queries with E5 page embeddings | 113/118 | 0.7234 | Passed |
| CUDA pages and queries on archived renders, torch 2.14 | 81/118 | 0.736 | Failed set agreement |

On November 27, 2026, the A100 partition indexed at about 0.7 seconds per page.
An eight-core CPU quota took about 115 seconds per page. The financial
experiments used the separately recorded CUDA condition for both arms.
Its similar aggregate recall does not establish interchangeable rankings.
See [E10](../experiments/frozen/e10/README.md) and the [GPU guide](ssp_cloud.md).

## Financial smoke review, November 30, 2026

Six development questions across FinanceBench and TAT-DQA produced 12 episodes
and 26 calls ($0.042887 charged). All passed schema, budget, identity and trace
checks. In the Amazon days-payable example the agent found all five operands
but could not combine an average balance with a flow across periods. It abstained.
This motivated the pre-run change to permit explicitly dated operands.

The [deviation record](../experiments/specs/fin_eval_v1_deviations.md)
documents the calculator, ceiling and protocol changes and the later use of
Claude to judge 138 blinded FinanceBench items. Four remained undecided.
See the [labelled results](../experiments/frozen/fin_eval_v1_labels/README.md).
