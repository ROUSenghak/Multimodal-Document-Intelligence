#!/usr/bin/env bash
# fin_eval_v1 FULL run (owner-approved 2026-11-30; protocol commit 596e8d4), detached from any terminal:
#   setsid nohup bash full.sh > logs/full_nohup.out 2>&1 &
# Runs ONCE: state/full.started blocks any second start, whatever happened. Never retried automatically.
# After the paid step (success or stop), the offline evaluation (no API call) is run on the run directory.
set -uo pipefail
REPO=/home/onyxia/work/Multimodal-Document-Intelligence
RUN=/home/onyxia/work/runs/fin_eval
STATE=$RUN/state LOGS=$RUN/logs
NB=notebooks/11_financial_evaluation.ipynb
mkdir -p "$STATE" "$LOGS"
log() { echo "$(date -u +%FT%TZ) $*" | tee -a "$LOGS/pipeline.log"; }

exec 9>"$RUN/pipeline.lock"
flock -n 9 || { log "full: another pipeline instance holds the lock: exiting"; exit 1; }
cd "$REPO"
if [ -f "$STATE/full.started" ]; then log "full: already started once ($(head -1 "$STATE/full.started")); never re-run automatically"; exit 0; fi
[ -f "$STATE/index.done" ] || { log "full: indexes not verified (state/index.done missing): not started"; exit 1; }
if pgrep -f "nbconvert.*11_financial_evaluation" >/dev/null; then log "full: a notebook-11 execution is running: not started"; exit 1; fi
if [ -n "$(git status --porcelain -- src experiments/specs notebooks/11_financial_evaluation.ipynb)" ]; then
  log "full: measured code, spec or notebook differ from the commit: not started"; exit 1; fi
[ -n "${OPENAI_API_KEY:-}" ] || { log "full: OPENAI_API_KEY is not in the environment: not started"; exit 1; }

{ date -u +%FT%TZ; git rev-parse HEAD; } > "$STATE/full.started"
log "full: start (commit $(git rev-parse --short HEAD))"
OPENAI_BASE_URL=https://api.openai.com/v1 VISUALDOC_FIN_MODE=full .venv/bin/jupyter nbconvert --to notebook --execute "$NB" \
  --output .11_full_run.ipynb --ExecutePreprocessor.kernel_name=visualdoc-cu126 --ExecutePreprocessor.timeout=-1 \
  >> "$LOGS/full.log" 2>&1
rc=$?
if [ $rc -eq 0 ]; then date -u +%FT%TZ > "$STATE/full.done"; log "full: finished (exit 0)"
else date -u +%FT%TZ > "$STATE/full.failed"; log "full: notebook exit $rc (a stop rule, an error or a ceiling stop; see logs/full.log); no retry"; fi

latest=$(ls -d experiments/runs/fin_eval/full_* 2>/dev/null | tail -1)
if [ -n "$latest" ]; then
  log "full: offline evaluation of $(basename "$latest") ($(wc -l < "$latest/items.jsonl") episode records)"
  VISUALDOC_FIN_MODE=offline VISUALDOC_FIN_EVAL_RUN=$(basename "$latest") .venv/bin/jupyter nbconvert --to notebook --execute "$NB" \
    --output .11_full_eval.ipynb --ExecutePreprocessor.kernel_name=python3 --ExecutePreprocessor.timeout=-1 >> "$LOGS/full.log" 2>&1
  log "full: offline evaluation exit $?"
fi
log "full: end"
