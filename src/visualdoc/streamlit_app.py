"""VisualDoc AI: a Streamlit front end over ``B1App`` (demo UI; the measured modules are untouched).

Run (from the repository root, in the GPU environment):

    scripts/run_demo.sh                 # offline: retrieval runs, answers are labelled placeholders
    VISUALDOC_LIVE=1 scripts/run_demo.sh  # live: paid calls to the reader, under the session ceiling

Settings come from the environment, read once when the app starts:
- VISUALDOC_LIVE=1                     live answers (needs OPENAI_API_KEY; paid)
- VISUALDOC_DEMO_DATA_DIR              caches, uploads and logs (default data/cache/demo, git-ignored)
- VISUALDOC_SESSION_CEILING_USD        session spend ceiling on the charged upper bound (default 1.00)
- VISUALDOC_DEVICE                     encoder device: cuda (default when available) or cpu
- VISUALDOC_ENCODER_CONDITION          cuda-torch2.14 on the GPU (default there), e5 otherwise

The page only calls B1App's public methods: open_document, save_upload, has_visual_index,
start_index_job, ask, ask_agent, page_png and zoom_png. Every guard (test-pool refusal, page and
upload limits, cost ceilings, citation and grounding checks) is the application's own.
"""
from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Any

import streamlit as st

from visualdoc.answering import NOT_ANSWERABLE
from visualdoc.app import REPO_ROOT, AgentAnswer, AppAnswer, B1App, CostRefused, Document, PoolDocumentRefused

SAMPLES_DIR = REPO_ROOT / "data" / "external" / "financebench" / "pdfs"
# Public filings with prebuilt visual indexes (copied into the demo data dir by scripts/run_demo.sh).
SAMPLES: dict[str, list[str]] = {
    "AMD_2022_10K": ["What was AMD's total net revenue in 2022, and how much did it grow from 2021?",
                     "What drove the decline in AMD's operating income in 2022?"],
    "BOEING_2022_10K": ["What was Boeing's gross margin in 2022?",
                        "Which business segments generated Boeing's revenue in 2022, and how much did each contribute?"],
    "MICROSOFT_2023_10K": ["What was Microsoft's operating margin in fiscal 2023?",
                           "How much did Microsoft spend on research and development in fiscal 2023?"],
    "NIKE_2023_10K": ["What was Nike's inventory turnover in fiscal 2023?",
                      "How much cash did Nike return to shareholders in fiscal 2023?"],
    "PEPSICO_2023Q1_EARNINGS": ["By how much did PepsiCo raise its 2023 organic revenue growth guidance?",
                                "What was PepsiCo's reported EPS in Q1 2023?"],
}


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name, default))
    except ValueError:
        return default


@st.cache_resource(show_spinner="Starting VisualDoc AI…")
def get_app() -> B1App:
    """One application (one spend ledger) shared by every browser session of this server."""
    import torch

    from visualdoc.visual_index import ColQwen2Encoder

    device = os.environ.get("VISUALDOC_DEVICE") or ("cuda" if torch.cuda.is_available() else "cpu")
    condition = os.environ.get("VISUALDOC_ENCODER_CONDITION") or ("cuda-torch2.14" if device.startswith("cuda") else "e5")
    data_dir = Path(os.environ.get("VISUALDOC_DEMO_DATA_DIR") or REPO_ROOT / "data" / "cache" / "demo")
    # The checkpoint is only checked here; the 4.4 GB model loads on the first question or index job.
    encoder = ColQwen2Encoder(work_dir=data_dir / "encoder_work", device=device, condition=condition)
    return B1App(data_dir=data_dir, live=os.environ.get("VISUALDOC_LIVE") == "1", encoder=encoder,
                 session_ceiling_usd=_env_float("VISUALDOC_SESSION_CEILING_USD", 1.00))


def answer_text(answer: Any) -> str:
    return "; ".join(str(item) for item in answer) if isinstance(answer, list) else str(answer)


def document_kind(document: Document) -> str:
    scanned = len(document.ocr_pages)
    if scanned == 0:
        return "digital"
    return "scanned" if scanned == document.page_count else f"mixed ({scanned} scanned pages)"


# --- sidebar: mode, spend, document ----------------------------------------------------------------


def sidebar(app: B1App) -> Document | None:
    st.sidebar.title("VisualDoc AI")
    st.sidebar.caption("Cited answers from financial documents")
    if app.live:
        st.sidebar.success("LIVE: questions call gpt-6-luna (paid)")
    else:
        st.sidebar.warning("OFFLINE: no model is called. Retrieval runs; answers are placeholders.")
    st.sidebar.progress(min(app.spent_usd / app.session_ceiling_usd, 1.0),
                        text=f"Session spend ${app.spent_usd:.4f} of ${app.session_ceiling_usd:.2f}")

    st.sidebar.subheader("Document")
    source = st.sidebar.radio("Source", ["Sample filing", "Upload a PDF"], horizontal=True, label_visibility="collapsed")
    document = None
    try:
        if source == "Sample filing":
            available = [name for name in SAMPLES if (SAMPLES_DIR / f"{name}.pdf").is_file()]
            if not available:
                st.sidebar.info("No sample filing on disk: upload a PDF.")
                return None
            name = st.sidebar.selectbox("Filing", available, format_func=lambda n: n.replace("_", " "))
            document = app.open_document(SAMPLES_DIR / f"{name}.pdf")
        else:
            upload = st.sidebar.file_uploader("PDF (up to 50 MB and 200 pages)", type=["pdf"])
            if upload is None:
                return None
            document = app.save_upload(upload.getvalue(), upload.name)
    except (ValueError, PermissionError, PoolDocumentRefused, OSError) as error:
        st.sidebar.error(str(error))
        return None

    st.sidebar.markdown(f"**{document.name}**  \n{document.page_count} pages · {document_kind(document)}")
    with st.sidebar:
        index_panel(app, document)
    return document


def index_panel(app: B1App, document: Document) -> None:
    """The document's visual index: ready, being built (a self-refreshing progress bar), or a button to build it."""
    job = app.index_jobs.get(document.sha256)
    if app.has_visual_index(document):
        st.success("Visual index ready: ColQwen2 page retrieval")
        return
    if job is not None and job.state == "running":
        index_progress(app, document)
        return
    if job is not None and job.state == "failed":
        st.error(f"Index build failed: {job.error}")
    st.info("No visual index yet: questions use keyword search (BM25) until it is built.")
    if st.button("Build visual index", key=f"index-{document.sha256}"):
        try:
            app.start_index_job(document)
        except RuntimeError as error:
            st.error(str(error))
        else:
            st.rerun()


@st.fragment(run_every=3)
def index_progress(app: B1App, document: Document) -> None:
    """Refreshes only while a build runs; reruns the whole page once the build has finished or failed."""
    job = app.index_jobs.get(document.sha256)
    if job is None or job.state != "running":
        st.rerun(scope="app")
    info = job.describe()
    st.progress(info["done"] / max(info["total"], 1),
                text=f"Indexing: {info['stage']} {info['done']}/{info['total']} pages ({info['elapsed_s']:.0f} s)")


# --- rendering -------------------------------------------------------------------------------------


def page_gallery(app: B1App, document: Document, pages: list[int], cited: list[int], labels: dict[int, str] | None = None):
    if not pages:
        st.caption("No page.")
        return
    columns = st.columns(min(len(pages), 4))
    for i, page in enumerate(pages):
        mark = " ✅ cited" if page in cited else ""
        extra = f" · {labels[page]}" if labels and labels.get(page) else ""
        with columns[i % len(columns)]:
            st.image(app.page_png(document, page), caption=f"p. {page}{extra}{mark}", width="stretch")


def evidence_table(evidence: list[Any], quote_scores: list, threshold: float) -> None:
    rows = []
    for (page, score), item in zip(quote_scores, evidence):
        quote = item["quote"] if isinstance(item, dict) else item.quote
        rows.append({"page": page, "quote": quote, "on the page": "found" if score >= threshold else "NOT found",
                     "match": round(score, 2)})
    if rows:
        st.dataframe(rows, hide_index=True, width="stretch")
    else:
        st.caption("No quotes.")


def show_b1(app: B1App, answer: AppAnswer, elapsed: float) -> None:
    r = answer.result
    reply = r.reply
    if answer.offline:
        st.warning("OFFLINE PLACEHOLDER: this is not a model answer.")
    if reply.error:
        st.error(f"No valid answer: {reply.error}")
    elif reply.answer == NOT_ANSWERABLE:
        st.info("Not answerable from the pages read.")
    else:
        st.success(answer_text(reply.answer))
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Cited pages", ", ".join(map(str, reply.cited_pages)) or "none")
    c2.metric("Citation check", "valid" if r.citations.ok else "invalid")
    c3.metric("Time", f"{elapsed:.1f} s")
    c4.metric("Cost", f"${answer.observed_usd:.4f}" if answer.observed_usd is not None else
              ("cached" if r.cache_hit else "$0 (offline)"))
    if answer.identity_warning:
        st.warning(f"Model identity: {answer.identity_warning}")

    evidence, pages = st.tabs(["Evidence", "Pages read"])
    with evidence:
        evidence_table(list(reply.evidence), list(r.grounding.quote_scores), r.grounding.threshold)
        st.caption("Quotes are matched against the page text: a trust signal, not a proof of correctness.")
    with pages:
        retriever = "ColQwen2 visual retrieval" if r.retriever == "visual" else "BM25 keyword search (fallback)"
        st.caption(f"Retriever: {retriever}" + (f" · {r.fallback_reason}" if r.fallback_reason else ""))
        page_gallery(app, answer.document, list(r.supplied_pages), list(reply.cited_pages))


def show_calculation(calc: dict[str, Any], chosen: bool) -> None:
    ok = calc["status"] == "ok"
    title = f"{'✅' if ok else '⛔'} {calc['calculation_id']}: {calc.get('metric') or 'expression'}"
    if ok:
        title += f" = {calc['result']} {calc.get('unit') or ''}" + (" · used in the answer" if chosen else "")
    else:
        title += " (refused)"
    with st.expander(title, expanded=chosen):
        if calc.get("definition"):
            st.caption(calc["definition"])
        st.code((calc.get("formula") or "") + ("\n" + calc["substituted"] if calc.get("substituted") else ""), language=None)
        operands = [{"operand": f"{o['id']}: {o['label']}", "value": o["value"], "unit": f"{o['unit']} / {o['scale']}",
                     "period": o["period"], "page": o["page"], "quote": o["quote"]} for o in calc.get("operands", [])]
        if operands:
            st.dataframe(operands, hide_index=True, width="stretch")
        failed = [check for check in calc.get("checks", []) if not check["ok"]]
        st.caption(f"Checks passed: {len(calc.get('checks', [])) - len(failed)}" + (f", failed: {len(failed)}" if failed else ""))
        for check in failed:
            st.error(f"{check['name']}: {check['detail']}")
        for flag in calc.get("flags", []):
            st.warning(flag)


def show_agent(app: B1App, answer: AgentAnswer) -> None:
    r = answer.result
    if answer.offline:
        st.warning("OFFLINE PLACEHOLDER: this is not a model answer.")
    if r.error:
        st.error(f"No valid answer: {r.error}")
    elif r.answer == NOT_ANSWERABLE:
        st.info("Not answerable from the pages the agent looked at.")
    else:
        st.success(answer_text(r.answer))
    for warning in r.warnings:
        st.warning(warning)
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Cited pages", ", ".join(map(str, r.cited_pages)) or "none")
    c2.metric("Citation check", "valid" if r.citations.get("ok") else "invalid")
    c3.metric("Model calls", f"{r.calls} / {r.limits.max_calls}")
    c4.metric("Time", f"{r.latency_s:.1f} s")
    c5.metric("Cost", f"${answer.observed_usd:.4f}" if answer.observed_usd is not None else "$0 (offline)")
    if answer.identity_warning:
        st.warning(f"Model identity: {answer.identity_warning}")

    tabs = st.tabs(["Steps", "Calculations", "Evidence", "Pages seen", "Zooms"])
    with tabs[0]:
        for step in r.steps:
            arguments = step.inputs.get("arguments", step.inputs)
            message = step.output.get("message") or step.output.get("error") or ""
            with st.expander(f"{step.call}. {step.action} · {step.latency_s:.1f} s"):
                st.json(arguments, expanded=True)
                if message:
                    st.text(str(message)[:2000])
        notes = []
        if r.forced_finish:
            notes.append("finish was forced on the last call")
        if r.aborted:
            notes.append(f"stopped: {r.aborted}")
        if notes:
            st.caption(" · ".join(notes))
    with tabs[1]:
        if r.calculations:
            for calc_id, calc in r.calculations.items():
                show_calculation(calc, calc_id == r.calculation_id)
            st.caption("Correct arithmetic is not a correct financial interpretation: check the operands and the formula.")
        else:
            st.caption("No calculation in this episode.")
    with tabs[2]:
        evidence_table(r.evidence, r.grounding.get("quote_scores", []), r.grounding.get("threshold", 0.9))
    with tabs[3]:
        how = {}
        zoomed = [z["page"] for z in r.zooms]
        for page in r.pages_seen:
            how[page] = ", ".join(label for label, pages in (("image", r.pages_viewed), ("zoom", zoomed),
                                                             ("text", r.pages_text)) if page in pages)
        retriever = "ColQwen2 visual retrieval" if r.retriever == "visual" else "BM25 keyword search (fallback)"
        st.caption(f"Started from B1's top {len(r.warm_pages)} pages {r.warm_pages} ({retriever})")
        page_gallery(app, answer.document, list(r.pages_seen), list(r.cited_pages), how)
    with tabs[4]:
        if r.zooms:
            columns = st.columns(min(len(r.zooms), 3))
            for i, zoom in enumerate(r.zooms):
                png = r.zoom_images.get(zoom["sha256"]) or app.zoom_png(zoom["sha256"])
                with columns[i % len(columns)]:
                    st.image(png, caption=f"p. {zoom['page']} · {zoom['zoom_factor']:.1f}x", width="stretch")
        else:
            st.caption("No zoom in this episode.")
    if answer.b1_fallback is not None:
        st.warning("The agent stopped on an API error. B1 answered instead:")
        show_b1(app, answer.b1_fallback, 0.0)
    elif answer.b1_fallback_error:
        st.error(f"The agent stopped on an API error, and B1 could not answer either: {answer.b1_fallback_error}")


# --- page ------------------------------------------------------------------------------------------


def main() -> None:
    st.set_page_config(page_title="VisualDoc AI", page_icon="📄", layout="wide")
    app = get_app()
    document = sidebar(app)

    st.title("Ask a financial document")
    st.caption("VisualDoc retrieves page images with ColQwen2 and answers with a vision-language model, citing the pages "
               "and quoting them. The agent mode can search, read more pages, zoom into tables and run a checked calculator.")
    if document is None:
        st.info("Choose a sample filing or upload a PDF in the sidebar.")
        return

    examples = SAMPLES.get(Path(document.name).stem, [])
    if examples:
        st.caption("Try:")
        columns = st.columns(len(examples))
        for column, example in zip(columns, examples):
            if column.button(example, key=f"ex-{example}", width="stretch"):
                st.session_state["question"] = example

    with st.form("ask"):
        question = st.text_area("Question", key="question", height=80, placeholder="e.g. What was the gross margin in 2022?")
        mode = st.radio("Mode", ["Agent (search, zoom, calculator)", "B1 (one read of the top 4 pages)"], horizontal=True)
        submitted = st.form_submit_button("Ask", type="primary")
    if submitted and question.strip():
        agent = mode.startswith("Agent")
        with st.spinner("Reading the document…" + (" (the first question also loads the encoder)" if not st.session_state.get("asked") else "")):
            started = time.perf_counter()
            try:
                answer = app.ask_agent(document, question) if agent else app.ask(document, question)
            except (CostRefused, ValueError, RuntimeError, PermissionError) as error:
                st.error(str(error))
                return
        st.session_state["asked"] = True
        st.session_state.setdefault("history", []).insert(0, (question, agent, answer, time.perf_counter() - started))

    for i, (asked, agent, answer, elapsed) in enumerate(st.session_state.get("history", [])):
        with st.container(border=True):
            st.markdown(f"**{'Agent' if agent else 'B1'} ·** {asked}")
            st.caption(answer.document.name)
            if agent:
                show_agent(app, answer)
            else:
                show_b1(app, answer, elapsed)
        if i == 0 and len(st.session_state["history"]) > 1:
            st.divider()
            st.caption("Earlier questions")


main()
