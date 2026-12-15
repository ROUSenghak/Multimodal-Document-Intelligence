#!/usr/bin/env bash
# Start the selected financial application. Pass a CLI subcommand (e.g. ask)
# to run the same backend without the browser.
set -euo pipefail
cd "$(dirname "$0")/.."
project_dir=$PWD
revision=7cd1d0fa772ac496436d09d8c3fadfc35c6c0f44
# Notebook 16 measures the working-tree candidate. Isolate the demo so the
# unvalidated calculator cannot silently enter the public application.
runtime=$(mktemp -d)
trap 'rm -rf -- "$runtime"' EXIT
git archive "$revision" src/visualdoc | tar -x -C "$runtime"
ln -s "$project_dir/data" "$runtime/data"
ln -s "$project_dir/resources" "$runtime/resources"
export PYTHONPATH="$runtime/src"
export OPENAI_BASE_URL="${OPENAI_BASE_URL:-https://api.openai.com/v1}"
# Never fetch a model at run time: the ColQwen2 checkpoint is read only from data/cache/hf/.
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
# GPU mode (Onyxia) uses .venv-cu126; local mode (Mac) uses .venv. VISUALDOC_VENV overrides both.
venv=${VISUALDOC_VENV:-$([[ -d .venv-cu126 ]] && echo .venv-cu126 || echo .venv)}
[[ -x "$venv/bin/python" ]] || { echo "No Python environment at $venv (see docs/local_mac.md)" >&2; exit 1; }
echo "Financial application v1.3.1 (7cd1d0f), environment $venv" >&2
# The product UI and its conversation layer sit on top of the pinned backend without changing its modules.
cp src/visualdoc/streamlit_app.py src/visualdoc/conversation.py "$runtime/src/visualdoc/"
if [[ ${1:-} == rehearse ]]; then  # one conversation through the UI's code path, printed (demo/README.md)
  shift
  "$venv/bin/python" -m visualdoc.conversation "$@"
  exit
fi
if (( $# )); then
  "$venv/bin/python" -m visualdoc.app "$@"
  exit
fi
port=${PORT:-8501}
if [[ -n "${VSCODE_PROXY_URI:-}" ]]; then
  echo "Open: ${VSCODE_PROXY_URI//\{\{port\}\}/$port}"
else
  echo "Open: http://127.0.0.1:$port"
fi
# The authenticated VS Code port proxy connects to loopback. Keep the port local.
"$venv/bin/python" -m streamlit run "$runtime/src/visualdoc/streamlit_app.py" \
  --server.port "$port" --server.address 127.0.0.1 --server.headless true \
  --server.maxUploadSize 50 --browser.gatherUsageStats false
