# Browser checks of the demo app

Interface tests in Chromium, with no paid call and no model download. `integration.cjs` drives two instances of the app:

- **8501, offline:** sample documents, suggested questions, follow-ups, Deep analysis, the page viewer (next, jump, previous, zoom), per-document conversations, New conversation, a scanned upload (OCR) and an invalid upload.
- **8502, live code path against `fake_openai.py`:** a citation chip opening the cited page with its quote highlighted, a follow-up rewrite, an abstention, a reply withheld by the checker (wrong year), a quota error and a rejected key. The mock's answers are scripted from the PDF's text. They test the interface only and must never appear in a demo.

From the repository root, in three terminals (the mock uses its own data directory so its replies never reach the demo cache):

```bash
env -u OPENAI_API_KEY VISUALDOC_LIVE=0 VISUALDOC_DEVICE=off scripts/run_demo.sh

.venv/bin/python tools/browser_check/fake_openai.py data/external/independent_filings/pdfs/mattel_2024_q4_release.pdf 8765

PORT=8502 VISUALDOC_LIVE=1 VISUALDOC_DEVICE=off VISUALDOC_CHAT=1 OPENAI_API_KEY=sk-mock-not-a-real-key \
  OPENAI_BASE_URL=http://127.0.0.1:8765/v1 VISUALDOC_DEMO_DATA_DIR="$(mktemp -d)" scripts/run_demo.sh
```

Then, with Playwright installed outside the repository (`npm i --prefix ~/.cache/visualdoc-pw playwright`):

```bash
NODE_PATH=~/.cache/visualdoc-pw/node_modules node tools/browser_check/integration.cjs
```

It prints one PASS or FAIL line per check, writes screenshots and `results.json`, and exits non-zero on any failure. The fake server does not implement the agent's tool calls, so Deep analysis is checked offline only here; its live behaviour is covered by the mocked-API unit tests and the rehearsal in [docs/demo.md](../../docs/demo.md).
