#!/usr/bin/env bash
# Start the VisualDoc AI Streamlit demo (GPU environment .venv-cu126).
#   scripts/run_demo.sh                    offline (no model call; answers are placeholders)
#   VISUALDOC_LIVE=1 scripts/run_demo.sh   live (paid; needs OPENAI_API_KEY exported)
set -euo pipefail
cd "$(dirname "$0")/.."
PORT="${PORT:-8501}"
export PYTHONPATH=src
export OPENAI_BASE_URL="${OPENAI_BASE_URL:-https://api.openai.com/v1}"   # the Datalab exports it empty
if [ -n "${VSCODE_PROXY_URI:-}" ]; then
  echo "Open: ${VSCODE_PROXY_URI//\{\{port\}\}/$PORT}"
else
  echo "Open: http://localhost:$PORT"
fi
# XSRF/CORS checks are off because the Datalab's authenticated VS Code proxy rewrites the origin.
exec .venv-cu126/bin/streamlit run src/visualdoc/streamlit_app.py --server.port "$PORT" --server.headless true \
  --server.enableCORS false --server.enableXsrfProtection false --browser.gatherUsageStats false
