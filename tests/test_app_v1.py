"""v1.0 application features: agent mode, background index jobs, zoom crops, and their web routes.

Every model here is a stand-in: the offline placeholder reader or a scripted mock of the paid API
(interface tests only, never results).
"""

import http.client
import json
import threading
import time
from types import SimpleNamespace
from urllib.parse import urlencode

import pymupdf
import pytest

from test_app import FakeEncoder, make_pdf, mocked_reply
from visualdoc.agent import prompt_token_bound
from visualdoc.app import B1App, OfflineAgentReader, _LockedEncoder, main
from visualdoc.web import TOKEN_HEADER, make_server


@pytest.fixture
def pdf(tmp_path):
    return make_pdf(tmp_path / "report.pdf")


def read_log(app):
    return [json.loads(line) for line in app.run_log_path.read_text().splitlines()]


class AgentAPI:
    """Mocked paid API. Agent requests (with tools) get the scripted tool calls; B1 requests get a B1 reply."""

    def __init__(self, steps, *, fail_agent_at=None):
        self.steps, self.fail_agent_at, self.requests = list(steps), fail_agent_at, []

    def __call__(self, **request):
        self.requests.append(request)
        if "tools" not in request:
            return mocked_reply({"answer": 495, "cited_pages": [1],
                                 "evidence": [{"page": 1, "quote": "In this report revenue grew to 495 million dollars."}]})
        agent_calls = sum("tools" in r for r in self.requests)
        if self.fail_agent_at == agent_calls:
            raise TimeoutError("mock transport interruption")
        name, args = FINISH_495 if request["tool_choice"] != "required" else self.steps.pop(0)
        call = SimpleNamespace(id=f"call_{agent_calls}", type="function",
                               function=SimpleNamespace(name=name, arguments=json.dumps(args)))
        usage = SimpleNamespace(prompt_tokens=prompt_token_bound(request) // 4, completion_tokens=50,
                                prompt_tokens_details=SimpleNamespace(cached_tokens=0))
        return SimpleNamespace(model="gpt-6-luna", system_fingerprint=None, usage=usage,
                               choices=[SimpleNamespace(finish_reason="tool_calls",
                                                        message=SimpleNamespace(content=None, tool_calls=[call]))])


FINISH_495 = ("finish", {"answer": 495, "cited_pages": [1], "calculation_id": None,
                         "evidence": [{"page": 1, "quote": "In this report revenue grew to 495 million dollars."}]})


def test_offline_agent_runs_the_loop_with_a_labelled_placeholder(tmp_path, pdf):
    app = B1App(data_dir=tmp_path / "data")
    answer = app.ask_agent(pdf, "How much did revenue grow?")
    result = answer.result
    assert answer.offline and result.answer == OfflineAgentReader.ANSWER and result.error is None
    assert [step.action for step in result.steps] == ["extract_text", "finish"]
    assert result.retriever == "bm25" and "no visual index" in result.retrieval_fallback_reason
    assert answer.charged_usd == 0 and app.spent_usd == 0
    payload = answer.to_dict()
    assert payload["workflow"] == "agent" and payload["offline_placeholder"] and "base64" not in json.dumps(payload, default=str)
    records = read_log(app)
    assert [r["record"] for r in records] == ["agent_call", "agent_call", "agent_answer"]


def test_live_agent_charges_each_call_before_sending_and_logs_attempts(tmp_path, pdf):
    api = AgentAPI([("search_pages", {"query": "revenue"}), ("read_pages", {"pages": [5]}), FINISH_495])
    app = B1App(data_dir=tmp_path / "data", live=True, create=api)
    answer = app.ask_agent(pdf, "How much did revenue grow?")
    result = answer.result
    assert result.answer == 495 and result.error is None and result.calls == 3 and not answer.offline
    assert result.steps[0].output["retriever"] == "bm25"  # no index: search falls back to text, and says so
    assert answer.charged_usd == pytest.approx(result.cost_upper_usd) and app.spent_usd == pytest.approx(result.cost_upper_usd)
    assert answer.observed_usd == pytest.approx(result.cost_observed_usd) and answer.observed_usd < answer.charged_usd
    records = read_log(app)
    attempts = [r for r in records if r["record"] == "attempt"]
    assert len(attempts) == 3 and all(r["workflow"] == "agent" for r in attempts)
    assert records[-1]["record"] == "agent_answer" and not records[-1]["fallback_used"]


def test_live_agent_respects_the_session_ceiling(tmp_path, pdf):
    api = AgentAPI([("search_pages", {"query": f"q{i}"}) for i in range(10)] + [FINISH_495])
    app = B1App(data_dir=tmp_path / "data", live=True, create=api, session_ceiling_usd=0.008)
    result = app.ask_agent(pdf, "How much did revenue grow?").result
    # The session's remainder caps the episode: it forces finish in time instead of running out mid-search.
    assert app.spent_usd <= 0.008 and result.forced_finish and result.answer == 495 and result.error is None
    assert len(api.requests) == len(result.steps) < 8


def test_an_api_error_falls_back_to_b1_and_says_so(tmp_path, pdf):
    api = AgentAPI([("search_pages", {"query": "revenue"})], fail_agent_at=2)
    app = B1App(data_dir=tmp_path / "data", live=True, create=api)
    answer = app.ask_agent(pdf, "How much did revenue grow?")
    assert answer.result.aborted.startswith("api_error") and answer.result.error is not None
    assert answer.b1_fallback is not None and answer.b1_fallback.result.reply.answer == 495
    assert answer.to_dict()["fallback"]["result"]["reply"]["answer"] == 495
    assert read_log(app)[-1]["fallback_used"] is True


def test_index_job_runs_in_the_background_and_reports_progress(tmp_path, pdf):
    class SlowEncoder(FakeEncoder):
        def __init__(self):
            super().__init__()
            self.gate = threading.Event()

        def encode_pages(self, pngs, progress=None):
            for done in range(1, len(pngs) + 1):
                if progress:
                    progress("vision", done, len(pngs))
            self.gate.wait(5)
            return super().encode_pages(pngs)

    encoder = SlowEncoder()
    app = B1App(data_dir=tmp_path / "data", encoder=encoder)
    other = app.open_document(make_pdf(tmp_path / "other.pdf", ["cash flow rose", "debt fell", "a new plant opened"]))
    encoder.gate.set()
    app.build_visual_index(other)  # an indexed document, to ask about while the encoder is busy
    encoder.gate.clear()
    document = app.open_document(pdf)
    assert not app.has_visual_index(document)
    job = app.start_index_job(document)
    deadline = time.time() + 5
    while job.done < 5 and time.time() < deadline:
        time.sleep(0.01)
    assert job.state == "running" and job.stage == "vision" and (job.done, job.total) == (5, 5)
    with pytest.raises(RuntimeError, match="another visual index"):
        app.start_index_job(document)
    # While the job holds the encoder, a new question does not wait: it falls back to BM25 with the reason.
    busy = app.ask(other, "Where did the new plant open?").result
    assert busy.retriever == "bm25" and "busy building a visual index" in busy.fallback_reason
    encoder.gate.set()
    while job.state == "running" and time.time() < deadline:
        time.sleep(0.01)
    assert job.state == "done" and app.has_visual_index(document)
    assert app.ask(document, "Which city has the new factory?").result.retriever == "visual"
    assert any(r["record"] == "index_job" and r["state"] == "done" for r in read_log(app))


def test_failed_index_job_is_reported_and_no_encoder_is_refused(tmp_path, pdf):
    class Broken(FakeEncoder):
        def encode_pages(self, pngs, progress=None):
            raise RuntimeError("out of memory")
    app = B1App(data_dir=tmp_path / "data", encoder=Broken())
    document = app.open_document(pdf)
    job = app.start_index_job(document)
    deadline = time.time() + 5
    while job.state == "running" and time.time() < deadline:
        time.sleep(0.01)
    assert job.state == "failed" and "out of memory" in job.error and not app.has_visual_index(document)
    with pytest.raises(RuntimeError, match="--load-encoder"):
        B1App(data_dir=tmp_path / "other").start_index_job(document)


def test_locked_encoder_refuses_queries_while_busy():
    locked = _LockedEncoder(FakeEncoder())
    locked.lock.acquire()
    with pytest.raises(RuntimeError, match="busy"):
        locked.encode_query("q")
    locked.lock.release()
    assert locked.encode_query("q").shape[1] == 128


def test_zoom_crops_are_stored_by_content_and_validated(tmp_path, pdf):
    app = B1App(data_dir=tmp_path / "data")
    from visualdoc.tools import zoom_region
    zoom = zoom_region(pdf, 1, [0, 0, 1, 0.5])
    app.save_zoom(zoom)
    assert app.zoom_png(zoom.sha256) == zoom.png
    for bad in ("../x", "A" * 64, ""):
        with pytest.raises(ValueError):
            app.zoom_png(bad)
    with pytest.raises(FileNotFoundError):
        app.zoom_png("0" * 64)


def test_cli_agent_mode(tmp_path, pdf, capsys):
    assert main(["--data-dir", str(tmp_path / "data"), "ask", str(pdf), "How much did revenue grow?", "--agent"]) == 0
    out = capsys.readouterr()
    assert "OFFLINE PLACEHOLDER" in out.out and "step 1: extract_text" in out.out and "Mode     : agent" in out.out
    assert main(["--data-dir", str(tmp_path / "data"), "ask", str(pdf), "q", "--agent", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["workflow"] == "agent"


# --- web ---------------------------------------------------------------------------------------------------


@pytest.fixture
def served(tmp_path, pdf):
    app = B1App(data_dir=tmp_path / "data", encoder=FakeEncoder())
    document = app.open_document(pdf)
    server = make_server(app, port=0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield server, app, document
    server.shutdown()
    server.server_close()
    thread.join(timeout=5)


def request(server, method, path, body=None, headers=None):
    connection = http.client.HTTPConnection("127.0.0.1", server.port, timeout=30)
    connection.request(method, path, body=body, headers={"Host": f"127.0.0.1:{server.port}", **(headers or {})})
    response = connection.getresponse()
    data = response.read()
    connection.close()
    return response.status, dict(response.getheaders()), data


def test_web_agent_mode_shows_the_trace_and_the_document_panel(served):
    server, app, document = served
    status, _, body = request(server, "GET", f"/?doc=sha:{document.sha256}")
    page = body.decode()
    assert status == 200 and "No visual index" in page and "Build visual index" in page and "5 pages" in page
    form = urlencode({"token": server.token, "doc": f"sha:{document.sha256}", "question": "How much did revenue grow?",
                      "mode": "agent", "k": "4"}).encode()
    status, _, body = request(server, "POST", "/ask", form, {"Content-Type": "application/x-www-form-urlencoded"})
    page = body.decode()
    assert status == 200 and "agent mode (experimental)" in page and "Execution trace" in page
    assert "extract_text" in page and "OFFLINE PLACEHOLDER" in page and "A valid citation is not a correct answer" in page
    status, _, body = request(server, "POST", "/api/ask", json.dumps({"doc": f"sha:{document.sha256}", "question": "q",
                                                                      "mode": "agent"}).encode(),
                              {TOKEN_HEADER: server.token, "Content-Type": "application/json"})
    assert status == 200 and json.loads(body)["workflow"] == "agent"
    status, _, body = request(server, "POST", "/api/ask", json.dumps({"doc": f"sha:{document.sha256}", "question": "q",
                                                                      "mode": "planner"}).encode(),
                              {TOKEN_HEADER: server.token, "Content-Type": "application/json"})
    assert status == 400 and "mode must be" in json.loads(body)["error"]


def test_web_index_route_starts_a_job_and_reports_it(served):
    server, app, document = served
    form = urlencode({"token": "wrong", "doc": f"sha:{document.sha256}"}).encode()
    status, _, _ = request(server, "POST", "/index", form, {"Content-Type": "application/x-www-form-urlencoded"})
    assert status == 403 and not app.index_jobs
    form = urlencode({"token": server.token, "doc": f"sha:{document.sha256}"}).encode()
    status, headers, _ = request(server, "POST", "/index", form, {"Content-Type": "application/x-www-form-urlencoded"})
    assert status == 303 and headers["Location"] == f"/?doc=sha:{document.sha256}"
    deadline = time.time() + 5
    while app.index_jobs[document.sha256].state == "running" and time.time() < deadline:
        time.sleep(0.01)
    status, _, body = request(server, "GET", f"/api/index?doc=sha:{document.sha256}")
    payload = json.loads(body)
    assert status == 200 and payload["indexed"] and payload["job"]["state"] == "done"
    assert "Visual index ready" in request(server, "GET", f"/?doc=sha:{document.sha256}")[2].decode()


def test_web_serves_only_stored_zoom_crops(served):
    server, app, document = served
    from visualdoc.tools import zoom_region
    zoom = zoom_region(document.path, 2, [0, 0, 1, 0.5])
    app.save_zoom(zoom)
    status, headers, body = request(server, "GET", f"/zoom/{zoom.sha256}.png")
    assert status == 200 and body == zoom.png and headers["Content-Type"] == "image/png"
    assert request(server, "GET", f"/zoom/{'0' * 64}.png")[0] == 404
    assert request(server, "GET", "/zoom/../../etc/passwd.png")[0] == 404


# --- encoder device and declared conditions ----------------------------------------------------------------


def test_encoder_conditions_are_explicit_and_bound_to_their_devices(tmp_path):
    from visualdoc.visual_index import (E5_ENCODER_IDENTITY, ENCODER_CONDITIONS, ColQwen2Encoder, check_library_versions,
                                        cpu_quota, default_device)
    fake = dict(load_model=lambda: None, load_processor=lambda: None)
    assert ColQwen2Encoder(work_dir=tmp_path, device="cpu", **fake).condition == "e5"
    with pytest.raises(ValueError, match="unknown encoder condition"):
        ColQwen2Encoder(work_dir=tmp_path, device="cpu", condition="gpu", **fake)
    with pytest.raises(ValueError, match="runs only on"):
        ColQwen2Encoder(work_dir=tmp_path, device="cpu", condition="cuda-torch2.14", **fake)
    with pytest.raises(ValueError, match="unknown encoder device"):
        ColQwen2Encoder(work_dir=tmp_path, device="tpu", **fake)
    gpu = ColQwen2Encoder(work_dir=tmp_path, device="cuda", condition="cuda-torch2.14", **fake)
    e5 = ColQwen2Encoder(work_dir=tmp_path, device="cuda", **fake)
    assert gpu.feature_dir != e5.feature_dir  # features of one condition are never reused by another
    # The declared condition relaxes only the torch version; the E5 condition still refuses torch 2.14.
    check_library_versions("2.14.0+cu126", "5.23.0", {**E5_ENCODER_IDENTITY, "torch": ENCODER_CONDITIONS["cuda-torch2.14"]["torch"]})
    with pytest.raises(RuntimeError, match="new condition"):
        check_library_versions("2.14.0+cu126", "5.23.0")
    assert default_device() in ("mps", "cpu") and cpu_quota() >= 1


def test_b1_fallback_failure_keeps_the_agent_trace(tmp_path, pdf):
    class APIDown(Exception):
        pass

    def down(**request):
        raise APIDown("connection refused")
    app = B1App(data_dir=tmp_path / "data", live=True, create=down)
    answer = app.ask_agent(pdf, "How much did revenue grow?")
    assert answer.result.aborted.startswith("api_error") and answer.b1_fallback is None
    assert "APIDown" in answer.b1_fallback_error and answer.to_dict()["fallback_error"] == answer.b1_fallback_error


def test_an_index_from_another_encoder_condition_is_not_reused(tmp_path, pdf):
    class OtherCondition(FakeEncoder):
        condition = "cuda-torch2.14"

        def describe(self):
            return {"encoder": "fake", "condition": self.condition}
    builder = B1App(data_dir=tmp_path / "data", encoder=OtherCondition())
    document = builder.open_document(pdf)
    builder.build_visual_index(document)
    assert builder.ask(document, "Where did the new factory open?").result.retriever == "visual"
    e5_app = B1App(data_dir=tmp_path / "data", encoder=FakeEncoder())
    result = e5_app.ask(e5_app.open_document(pdf), "Where did the new factory open?").result
    assert result.retriever == "bm25" and "encoder condition 'cuda-torch2.14'" in result.fallback_reason
