#!/usr/bin/env bash
# Progress of the fin_eval pipeline: state, processes, index count, recent log lines.
R=/home/onyxia/work/runs/fin_eval; REPO=/home/onyxia/work/Multimodal-Document-Intelligence
echo "== state:"; ls -l --time-style=+%FT%T "$R/state" | tail -n +2 | awk '{print "   " $6, $7}'
echo "== processes (no TTY '?' = detached):"
ps -eo pid,sid,tty,etime,pcpu,rss,cmd | grep -E "pipeline.sh|nbconvert|ipykernel_launcher" | grep -v grep | cut -c1-150 | sed 's/^/   /'
n=$(find "$REPO/data/cache/fin_eval/visual_index" -name "*.safetensors" -not -path "*queries*" 2>/dev/null | wc -l)
f=$(find "$REPO/data/cache/fin_eval/encoder_work" -name "*.safetensors" -not -name "weights*" 2>/dev/null | wc -l)
echo "== indexes stored: $n / 258 documents; pass-1 page features pending for the current document: $f"
echo "== pipeline log:"; tail -n 8 "$R/logs/pipeline.log" 2>/dev/null | sed 's/^/   /'
ls -d "$REPO"/experiments/runs/fin_eval/smoke_* 2>/dev/null | sed 's/^/== smoke run dir: /'
latest=$(ls -d "$REPO"/experiments/runs/fin_eval/full_* 2>/dev/null | tail -1)
[ -n "$latest" ] && echo "== full run: $(basename "$latest"): $(wc -l < "$latest/items.jsonl" 2>/dev/null || echo 0) of 1224 episodes (408 blocks x 3 arms)"
