"""OCR latency on Five Below: render vs Tesseract, thread effect, page-parallel identity and speed-up."""
import json, os, sys, time, hashlib
from concurrent.futures import ProcessPoolExecutor
REPO = "/home/onyxia/work/Multimodal-Document-Intelligence"
sys.path.insert(0, REPO + "/src")
import pymupdf
from visualdoc.documents import page_text, OCR_DPI, OCR_LANGUAGE, DEFAULT_TESSDATA_DIR
PDF = REPO + "/data/external/fiscal_dev/pdfs/fivebelow_fy2024_ar.pdf"
out = {"cpus": os.cpu_count(), "affinity": len(os.sched_getaffinity(0)), "OMP_THREAD_LIMIT": os.environ.get("OMP_THREAD_LIMIT")}

def ocr_one(n):
    d = pymupdf.open(PDF); t0 = time.perf_counter(); t = page_text(d[n - 1]); return n, t.text, t.ocr_used, time.perf_counter() - t0

doc = pymupdf.open(PDF)
sample = [5, 20, 35, 50, 53, 54, 70, 80]
parts = []
for n in sample:
    p = doc[n - 1]
    t0 = time.perf_counter(); p.get_pixmap(dpi=OCR_DPI); t1 = time.perf_counter()
    p.get_textpage_ocr(language=OCR_LANGUAGE, dpi=OCR_DPI, full=True, tessdata=str(DEFAULT_TESSDATA_DIR)); t2 = time.perf_counter()
    parts.append({"page": n, "render_s": round(t1 - t0, 3), "render_plus_ocr_s": round(t2 - t1, 3)})
out["per_page"] = parts
pages = list(range(1, doc.page_count + 1))
t0 = time.perf_counter(); seq = [ocr_one(n) for n in pages]; out["sequential_s"] = round(time.perf_counter() - t0, 1)
ref = {n: hashlib.sha256(t.encode()).hexdigest() for n, t, _, _ in seq}
out["ocr_pages"] = sum(o for _, _, o, _ in seq)
for workers in (4, 8):
    t0 = time.perf_counter()
    with ProcessPoolExecutor(workers) as ex:
        par = list(ex.map(ocr_one, pages))
    out[f"parallel_{workers}_s"] = round(time.perf_counter() - t0, 1)
    out[f"parallel_{workers}_identical_pages"] = sum(hashlib.sha256(t.encode()).hexdigest() == ref[n] for n, t, _, _ in par)
t0 = time.perf_counter(); again = [ocr_one(n) for n in pages[:10]]
out["sequential_repeat_identical_first10"] = sum(hashlib.sha256(t.encode()).hexdigest() == ref[n] for n, t, _, _ in again)
print(json.dumps(out, indent=1))
