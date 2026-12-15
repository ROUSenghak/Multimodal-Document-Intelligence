"""MOCK OpenAI-compatible server for browser interface tests only. Never a source of demo answers.

Answers B1 readings, follow-up rewrites and replies from the Mattel PDF's own text, so citations, quotes and the
viewer can be exercised in Chromium without a paid call. Trigger words in a question force failure paths.
"""
import json
import re
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import fitz

PAGES = [page.get_text() for page in fitz.open(sys.argv[1])]
PORT = int(sys.argv[2]) if len(sys.argv) > 2 else 8765


def line_with(page, needle):
    return next((l.strip() for l in PAGES[page - 1].splitlines() if needle in l), None)


def completion(model, payload):
    return {"id": "mock", "object": "chat.completion", "created": 0, "model": model, "system_fingerprint": "MOCK",
            "choices": [{"index": 0, "finish_reason": "stop",
                         "message": {"role": "assistant", "content": json.dumps(payload)}}],
            "usage": {"prompt_tokens": 3000, "completion_tokens": 60, "total_tokens": 3060}}


def b1(text, pages):
    question = re.search(r"Question: (.*)", text).group(1)
    if "MOCK-401" in question:
        return 401, {"error": {"message": "Incorrect API key provided", "type": "invalid_request_error",
                               "code": "invalid_api_key"}}
    if "MOCK-429" in question:
        return 429, {"error": {"message": "You exceeded your current quota", "type": "insufficient_quota",
                               "code": "insufficient_quota"}}
    if "share price" in question.lower():
        return 200, {"answer": "Not answerable", "cited_pages": [], "evidence": []}
    for needle, answer in [("5,380", "$5,380 million"), ("1.66", "$1.66 to $1.72"), ("$1,646", "$1,646 million")]:
        for page in pages:
            line = line_with(page, needle)
            if line and (needle != "5,380" or "full" in question.lower() or "2023" in question):
                return 200, {"answer": answer, "cited_pages": [page], "evidence": [{"page": page, "quote": line}]}
    for page in pages:
        line = next((l.strip() for l in PAGES[page - 1].splitlines() if re.search(r"\$\d", l) and len(l) > 30), None)
        if line:
            return 200, {"answer": re.findall(r"\$\d[\d,.]*", line)[0], "cited_pages": [page],
                         "evidence": [{"page": page, "quote": line}]}
    return 200, {"answer": "Not answerable", "cited_pages": [], "evidence": []}


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        kind = body.get("response_format", {}).get("json_schema", {}).get("name")
        text = "\n".join(part if isinstance(part, str) else "\n".join(p.get("text", "") for p in part)
                         for part in (m["content"] for m in body["messages"]))
        status, payload = 200, None
        if kind == "b1_answer":
            status, payload = b1(text, [int(n) for n in re.findall(r"\[Page (\d+)\]", text)])
        elif kind == "standalone_question":
            latest = text.rsplit("Latest message: ", 1)[-1].strip()
            payload = {"question": "How did Mattel's full-year 2024 net sales compare with 2023?"
                       if "2023" in latest else latest}
        elif kind == "reply":
            answer = json.loads(re.search(r"Verified answer: (.*)", text).group(1))
            page = re.search(r"Cited pages: p\. (\d+)", text).group(1)
            message = re.search(r"User's latest message: (.*)", text).group(1)
            year = "2023" if "MOCK-BADYEAR" in message else "2024"  # wrong year: the checker must withhold it
            payload = {"reply": f"Mattel's {year} figure was **{answer}** [p. {page}]."}
        else:
            status, payload = 400, {"error": {"message": f"mock does not handle {kind}"}}
        data = json.dumps(completion(body.get("model"), payload) if status == 200 else payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


ThreadingHTTPServer(("127.0.0.1", PORT), Handler).serve_forever()
