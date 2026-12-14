"""Ingestion benchmark for v1.3.1 (P5 page-text store, P6 page-parallel OCR) on the 11 fiscal_dev filings.

Each measurement runs in a fresh Python process (a restart), so timings, peak memory and CPU time are its own.
    python ingest_bench.py --repo REPO --out OUT.jsonl --work DIR
Arms per filing: seq_cold (ocr_workers=1, empty store = v1.3.0's work), par_cold (ocr_workers=4, empty store),
reopen (new process, par_cold's store), extract (documents.extract_pages, the frozen policy's reference text).
"""
import argparse, hashlib, json, os, resource, shutil, subprocess, sys, time
from pathlib import Path

def one(repo, arm, pdf, data_dir, index_dir):
    sys.path.insert(0, str(Path(repo) / "src"))
    t0 = time.perf_counter()
    from visualdoc.app import B1App
    from visualdoc.documents import extract_pages
    from visualdoc.visual_index import IndexKey, VisualIndexStore
    import_s = time.perf_counter() - t0
    out = {"arm": arm, "pdf": Path(pdf).name, "import_s": round(import_s, 3)}
    t0 = time.perf_counter()
    if arm == "extract":
        pages = extract_pages(pdf)
        texts = {p.page: p.text for p in pages}
        ocr = [p.page for p in pages if p.ocr_used]
        out["extract_s"] = round(time.perf_counter() - t0, 3)
    else:
        app = B1App(data_dir=data_dir, ocr_workers=1 if arm == "seq_cold" else 4)
        doc = app.open_document(pdf)
        t1 = time.perf_counter()
        texts = app.page_texts(doc)
        t2 = time.perf_counter()
        note = app.fiscal_note(doc)
        t3 = time.perf_counter()
        ocr = list(doc.ocr_pages)
        out.update({"open_s": round(t1 - t0, 3), "page_texts_s": round(t2 - t1, 3), "fiscal_note_s": round(t3 - t2, 3),
                    "first_ready_s": round(t3 - t0, 3), "stats": app.text_stats[doc.sha256],
                    "note_sha256": hashlib.sha256((note or "").encode()).hexdigest(), "pages": doc.page_count})
        key = IndexKey(doc.sha256)
        store = VisualIndexStore(index_dir)
        if store.has(key):
            t4 = time.perf_counter(); emb = store.load(key); out["visual_index_load_s"] = round(time.perf_counter() - t4, 3)
            out["visual_index_pages"] = len(emb)
    out["ocr_pages"] = ocr
    out["texts_sha256"] = hashlib.sha256(json.dumps(texts, sort_keys=True).encode()).hexdigest()
    out["page_sha256"] = {n: hashlib.sha256(t.encode()).hexdigest()[:16] for n, t in texts.items()}
    me, kids = resource.getrusage(resource.RUSAGE_SELF), resource.getrusage(resource.RUSAGE_CHILDREN)
    out.update({"wall_s": round(time.perf_counter() - t0, 3), "cpu_self_s": round(me.ru_utime + me.ru_stime, 2),
                "cpu_children_s": round(kids.ru_utime + kids.ru_stime, 2),
                "peak_rss_self_mb": round(me.ru_maxrss / 1024), "peak_rss_child_max_mb": round(kids.ru_maxrss / 1024)})
    print(json.dumps(out))

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    for a in ("--repo", "--out", "--work"): ap.add_argument(a, required=True)
    ap.add_argument("--one", nargs=4)
    args = ap.parse_args()
    if args.one:
        one(args.repo, *args.one); sys.exit(0)
    repo, work = Path(args.repo), Path(args.work)
    index_dir = repo / "experiments/runs/fiscal_dev/work/run/candidate/visual_index"
    pdfs = sorted((repo / "data/external/fiscal_dev/pdfs").glob("*.pdf"))
    with open(args.out, "a") as log:
        log.write(json.dumps({"event": "start", "cpu_max": Path("/sys/fs/cgroup/cpu.max").read_text().strip(),
                              "nproc": os.cpu_count(), "time": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}) + "\n")
        for pdf in pdfs:
            for arm in ("extract", "seq_cold", "par_cold", "reopen"):
                data = work / pdf.stem / ("seq" if arm == "seq_cold" else "par")
                if arm in ("seq_cold", "par_cold"):
                    shutil.rmtree(data, ignore_errors=True)
                proc = subprocess.run([sys.executable, __file__, "--repo", str(repo), "--out", args.out, "--work", str(work),
                                       "--one", arm, str(pdf), str(data), str(index_dir)], capture_output=True, text=True)
                line = proc.stdout.strip().splitlines()[-1] if proc.returncode == 0 else json.dumps(
                    {"arm": arm, "pdf": pdf.name, "error": proc.stderr[-2000:]})
                log.write(line + "\n"); log.flush()
        log.write(json.dumps({"event": "done"}) + "\n")
