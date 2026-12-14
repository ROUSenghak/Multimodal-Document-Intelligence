# Consolidation handoff · 2026-12-02

Started from a clean consolidation/v1.4 at 440bf38. Both Onyxia environments, the local filings and the previous runs were present. The checkpoint includes the consolidation spec and Notebook 16. Notebook 15 froze the ingestion comparison, retrieval diagnostic and calculator development cases. The earlier evaluation log ends at a missing worker directory. Its process status cannot establish completion. An ignored Phase 6 JSON already records offline integration checks, including invalid uploads, OCR, document switching and a mocked client.

**Release decision.** Use v1.3.1 (7cd1d0f). It retains the adopted filing-specific fiscal definitions and garbled-layer OCR, adding text caching and bounded OCR workers. The branch also contains v1.4.0's relaxed row quote matching. End-to-end evidence for adopting that change is outstanding.

**Protocol incident.** The original consolidation spec bundles protected financial evaluation items with public configuration. During recovery one agent's tool output displayed part of the U questions and labels. A second agent read the combined file with truncated output. No item content is reproduced here. No paid calls were made, no exposed items may be used for engineering or tuning, and this set can no longer be described as fully blind to this team. Have an independent owner adjudicate its use before any paid evaluation. The previously frozen MMLongBench-Doc final benchmark is a different dataset.

| Work | Acceptance evidence | Progress |
|---|---|---|
| Notebook 16 | Fresh-kernel dry run, complete uniquely paired events, valid worker lifecycle, zero paid calls, development-only inputs | Passed. 320/320, zero spend |
| Application | Selected v1.3.1 backend, independent PDF, OCR, fallback, CUDA visual retrieval, Chromium interaction and failure paths | Passed offline; live answers on new fixture untested |
| Science | 406 hashes, two version manifests, page parity, threshold discrepancies, negative results and uncertainty | Offline audit complete; paid contrast and human review outstanding |
| Delivery | Reproducible launcher, scenario guide, architecture, full test result and Git checkpoint | Delivered on consolidation/v1.4 |

## Validation evidence

- All 17 numbered notebooks pass nbformat validation. Prior saved execution exists for 00–15. Frozen historical evaluations, including the M1-only indexing condition, were preserved. All 29 frozen-package manifests verified.
- Both environments report healthy package dependencies. The initial CUDA-environment suite recorded 490 passes and two historical parity failures in 211.92 s. After adding the offline call-counter regression test, the full suite recorded 491 passes and the same two failures in 250.30 s. The development PDF OCR digest differs from the frozen Mac output; the installed CUDA build of torch is 2.14, while the E5 test requires 2.15. Neither reference was relaxed.
- Chromium exercised upload, local OCR, a real index build and retrieval across the demo scenarios. The historical model replay uses the pre-existing fiscal development record for Mattel cell 30, with its source table. No live reader or paid API was used in finalization.

The CPU suite finished with 460 passed, one failing Mac OCR comparison and the Streamlit module skipped (163.57 s). The E5 processor identity test passes in this pinned CPU environment. The CUDA run includes the Streamlit tests. After the UI update the CPU version-provenance test was rerun and passed. Logs are retained locally under `experiments/runs/finalization/`. All 406 manifest entries across 29 frozen packages and the 4,418,454,832-byte ColQwen2 weights passed their digest checks. No change was made to a frozen artifact.

## Demo acceptance

Start from the root with `VISUALDOC_LIVE=0 scripts/run_demo.sh`. The launcher selects backend commit `7cd1d0f` and the separately hash-recorded current UI. The five-page upload, six questions and one repeat are documented in the [demo guide](docs/application.md). Chromium exercised both BM25 and real ColQwen2. The scanned chart ranked first and the multi-page question returned both required pages. A GPU allocation failure surfaced in the interface and a retry subsequently indexed the PDF. Two scripted model episodes exercised the actual calculator and source pages. All 32 interface tests passed against the archived backend. Chromium also verified the revised offline agent call counter. The [Mattel walkthrough](docs/demo_replay.md) reproduces a recorded v1.3.0 paid development answer.

## Notebook 16 rehearsal

The old wrapper ran nbconvert followed by an echo and a tail command. That sequence reported the final shell command’s status. The original log shows the missing worker directory, and the previous session recorded the OCR spawn bootstrap error. Checkpoint 440bf38 already contained the guarded worker entry point. The current notebook creates the output directory, propagates worker errors, records the generated worker per run and validates the emitted events against the plan.

From the project root, reproduce the rehearsal using:

```bash
env -u OPENAI_API_KEY VISUALDOC_CEV_MODE=dry HF_HUB_OFFLINE=1 \
  .venv/bin/jupyter nbconvert --to notebook --execute \
  --ExecutePreprocessor.timeout=-1 \
  --output="$PWD/experiments/runs/consolidation_eval/rehearsal.ipynb" \
  notebooks/16_consolidation_evaluation.ipynb
```

The final fresh kernel executed all 16 code cells. Four negative fixtures rejected a missing terminal record, a missing cell, a duplicate cell and a stopped run. The exported HTML and two Chromium screenshots were inspected, including the final analysis table. Local artifacts are in `experiments/runs/consolidation_eval/20261202T134526.968618Z/`. The log contains one start, 44 ingest records, 320 ordered unique successful cells and one terminal completion. Of these, 282 used visual retrieval and 38 used reciprocal rank fusion. The design covers 152 development stand-ins for U, 96 paraphrase cells and 72 scan cells. The Python file-access audit denied reads of the protected financial inputs. The scripted reader produced zero billed calls and no release decision. A separate cold run processed all 274 pages across the three development scan PDFs using OCR.

| Local artifact | SHA-256 |
|---|---|
| dry.jsonl | `9bfadcacb83af35091c00e2f62a7f4f82334779fdea4a431b9a644ca1b899ce9` |
| analysis_dry.json | `ae832a6fd54c9186107445efc457dd5b020407153dd3770b726a51e67ec16a12` |
| cev_worker.py | `f04f0c6ea26f7093cf580747c2c49983594c012e59b29a0ed1a7720a656befaa` |

## Protected financial specification

SHA-256 of the committed paid spec is `bce182e6ff1bb31026722e13975f2245e8990bfc0975be8e2008970267216387`, unchanged from 440bf38. Future offline executions use the separate development-only rehearsal file. Earlier agent inspection of the combined spec remains a protocol deviation.

## Authorization and scientific acceptance

The committed protocol is unapproved. Keep the four-filing financial evaluation under independent control. If the owner accepts the recorded exposure and authorizes expenditure, supply a separate approved protocol copy, identical except for an added approval object with `status` equal to `approved` and `spec_sha256` equal to the SHA-256 of `json.dumps(original_protocol, sort_keys=True).encode()`. Export the API key privately. Notebook 16 validates that approval against the committed protocol. If independence requires new data, a separately frozen evaluation will be needed. The existing plan comprises 320 cells. It estimates USD 1.328 charged, approximately USD 0.491 at observed token usage, with a hard USD 2.00 charged ceiling. The figure for observed usage is an estimate based on historical runs.

From the project root, on this instance with the local PDFs, weights and both environments available:

```bash
VISUALDOC_CEV_MODE=run \
VISUALDOC_CEV_APPROVED_SPEC="$PWD/experiments/runs/consolidation_eval/owner-approved-spec.json" \
.venv/bin/jupyter nbconvert --to notebook --execute \
  --ExecutePreprocessor.timeout=-1 \
  --output="$PWD/experiments/runs/consolidation_eval/paid.ipynb" \
  notebooks/16_consolidation_evaluation.ipynb
```

The expected paid artifacts include a new timestamped run JSONL, worker log, analysis JSON and C7 page-review queue. Record the observed model identity and failures, verify the terminal event and exact planned cells, and have an independent reviewer check every C7-accepted operand before applying the frozen decision. An incomplete run or a scripted answer cannot pass the scientific gate.
